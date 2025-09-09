"""
sales_agent.py

Single-file demo of a "super smart" AI agent for a Power BI Sales Dashboard.

How to run:
    1) Create a venv and install requirements (see requirements below).
    2) Run for interactive CLI:
         python sales_agent.py --mode cli
    3) Run server (FastAPI):
         uvicorn sales_agent:app --reload --port 8000
       Then call POST /query with JSON {"query": "..."}
    4) Optionally configure OPENAI_API_KEY to enable LLM/RAG features.

Main components:
 - Demo data generator
 - Data prep & feature engineering
 - Forecast model (global RandomForest) + simple group forecast
 - Anomaly detection (IsolationForest on residuals)
 - Segmentation (KMeans) for quick insights
 - Agent tools (insight functions) that can be called by LLM agent or CLI
 - LangChain-based conversational agent (optional)
 - FastAPI endpoints for external integration (Power BI)
"""

import os
import json
import time
import argparse
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd

# ML libs
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

# Lightweight web API
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Optional: LLM / RAG (wrapped so agent still works without them)
try:
    from langchain import OpenAI
    from langchain.chains import ConversationalRetrievalChain
    from langchain.embeddings import OpenAIEmbeddings
    from langchain.vectorstores import Chroma
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

# ---------------------------
# 1) Demo data generator
# ---------------------------
def generate_demo_sales_data(
    start_date: str = "2023-01-01",
    end_date: str = None,
    n_products: int = 25,
    regions: List[str] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic synthetic sales transaction data.

    Columns:
      - date, order_id, product_id, product_name, category, region, country,
        qty, unit_price, revenue, cost, profit, channel, customer_segment
    """
    np.random.seed(seed)
    if regions is None:
        regions = ["North", "South", "East", "West", "Central"]
    if end_date is None:
        end_date = (pd.to_datetime(start_date) + pd.DateOffset(months=18)).strftime("%Y-%m-%d")

    dates = pd.date_range(start_date, end_date, freq="D")
    product_ids = list(range(1000, 1000 + n_products))
    categories = ["Electronics", "Furniture", "Office Supplies", "Clothing", "Accessories"]
    channels = ["Online", "Retail", "Distributor"]
    customer_segments = ["Small Business", "Corporate", "Consumer"]

    rows = []
    order_counter = 1
    for date in dates:
        # base seasonality: more sales on weekdays and end-of-quarter bump
        weekday = date.weekday()
        weekday_multiplier = 1.0 + (0.1 if weekday >= 4 else 0)  # Friday/Sat bump
        month = date.month
        quarter_bump = 1.2 if month in [3,6,9,12] and np.random.rand() < 0.15 else 1.0

        daily_orders = np.random.poisson(60 * weekday_multiplier * quarter_bump)
        for _ in range(max(1, daily_orders)):
            pid = np.random.choice(product_ids, p=None)
            pname = f"Product-{pid}"
            category = np.random.choice(categories, p=[0.25,0.15,0.3,0.2,0.1])
            region = np.random.choice(regions)
            country = region + "-Country"
            channel = np.random.choice(channels, p=[0.5,0.3,0.2])
            cust_seg = np.random.choice(customer_segments, p=[0.3,0.4,0.3])

            # price depends on category
            base_price = {
                "Electronics": 250,
                "Furniture": 600,
                "Office Supplies": 30,
                "Clothing": 60,
                "Accessories": 25
            }[category]
            unit_price = np.round(base_price * np.random.uniform(0.5, 1.5), 2)
            qty = np.random.choice([1,1,1,2,3,5], p=[0.5,0.2,0.1,0.1,0.05,0.05])
            revenue = round(unit_price * qty, 2)
            cost = round(revenue * np.random.uniform(0.5, 0.85), 2)
            profit = round(revenue - cost, 2)

            rows.append({
                "date": date,
                "order_id": f"ORD-{order_counter}",
                "product_id": pid,
                "product_name": pname,
                "category": category,
                "region": region,
                "country": country,
                "qty": qty,
                "unit_price": unit_price,
                "revenue": revenue,
                "cost": cost,
                "profit": profit,
                "channel": channel,
                "customer_segment": cust_seg
            })
            order_counter += 1

    df = pd.DataFrame(rows)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# ---------------------------
# 2) Data preparation & utils
# ---------------------------
def aggregate_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions into daily totals and keep product/region as options."""
    daily = (
        df.groupby("date")
          .agg(total_revenue=("revenue","sum"),
               total_qty=("qty","sum"),
               total_profit=("profit","sum"),
               orders=("order_id","nunique"))
          .reset_index()
    )
    # rolling features for quick analysis
    daily["rev_7d_ma"] = daily["total_revenue"].rolling(7, min_periods=1).mean()
    daily["rev_30d_ma"] = daily["total_revenue"].rolling(30, min_periods=1).mean()
    return daily

def create_grouped_time_series(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """
    Produce a time-series aggregated dataframe for group columns.
    Example: group_cols=['product_name'] or ['region'].
    """
    gdf = (
        df.groupby(group_cols + ["date"])
          .agg(revenue=("revenue", "sum"),
               qty=("qty", "sum"),
               profit=("profit", "sum"))
          .reset_index()
    )
    return gdf

# ---------------------------
# 3) Forecast model (global) + group forecasting helper
# ---------------------------
class ForecastModel:
    """
    Global forecasting model (RandomForest on lag features).
    Also includes a simple linear-extrapolation fallback for group-level forecasts.
    """
    def __init__(self, model_path: str = "forecast_rf.joblib"):
        self.model_path = model_path
        self.model = None
        self.feature_cols = []
        self.label_col = "total_revenue"

    def _make_supervised(self, daily_df: pd.DataFrame, lags: int = 14):
        """Create lag features from daily aggregated totals."""
        df = daily_df[["date", "total_revenue"]].copy()
        df = df.sort_values("date").reset_index(drop=True)
        for lag in range(1, lags+1):
            df[f"lag_{lag}"] = df["total_revenue"].shift(lag)
        df.dropna(inplace=True)
        X = df[[c for c in df.columns if c.startswith("lag_")]]
        y = df["total_revenue"]
        return X, y, df["date"]

    def train(self, daily_df: pd.DataFrame):
        X, y, dates = self._make_supervised(daily_df, lags=14)
        self.feature_cols = X.columns.tolist()
        rf = RandomForestRegressor(n_estimators=200, random_state=0)
        rf.fit(X, y)
        self.model = rf
        joblib.dump({"model": rf, "features": self.feature_cols}, self.model_path)
        print(f"[ForecastModel] Trained and saved to {self.model_path}")

    def load(self):
        if os.path.exists(self.model_path):
            obj = joblib.load(self.model_path)
            self.model = obj["model"]
            self.feature_cols = obj["features"]
            print(f"[ForecastModel] Loaded model from {self.model_path}")
            return True
        return False

    def predict_next_days(self, recent_daily_df: pd.DataFrame, n_days: int = 14) -> pd.DataFrame:
        """
        Predict the next n_days total_revenue using iterative prediction on lag features.
        recent_daily_df should have at least max(lags) rows.
        """
        if self.model is None:
            raise RuntimeError("Forecast model not loaded or trained.")
        lags = len(self.feature_cols)
        history = recent_daily_df.sort_values("date")["total_revenue"].tolist()
        preds = []
        for _ in range(n_days):
            if len(history) < lags:
                raise RuntimeError("Not enough history for prediction")
            last_lags = history[-lags:]
            X = np.array(last_lags[::-1]).reshape(1, -1)  # reverse as lag_1 is most recent
            # NOTE: Feature order must match
            X = X[:, :len(self.feature_cols)]
            next_pred = float(self.model.predict(X)[0])
            preds.append(next_pred)
            history.append(next_pred)
        future_dates = [recent_daily_df["date"].max() + pd.Timedelta(days=i+1) for i in range(n_days)]
        return pd.DataFrame({"date": future_dates, "predicted_revenue": preds})

    def simple_group_forecast(self, group_ts: pd.DataFrame, days_ahead: int = 14) -> pd.DataFrame:
        """
        Fast fallback for group-level forecasts (product or region).
        Uses linear regression on the last 30 days of revenue for that group to extrapolate.
        """
        ts = group_ts.sort_values("date").reset_index(drop=True)
        window = min(60, len(ts))
        if window < 7:
            # Very short time-series: fallback to mean
            mean_rev = ts["revenue"].mean() if len(ts)>0 else 0.0
            future = [mean_rev] * days_ahead
            future_dates = [ts["date"].max() + pd.Timedelta(days=i+1) for i in range(days_ahead)]
            return pd.DataFrame({"date": future_dates, "predicted_revenue": future})

        sub = ts.iloc[-window:]
        # x as days index
        x = np.arange(len(sub)).reshape(-1, 1)
        y = sub["revenue"].values
        lr = LinearRegression()
        lr.fit(x, y)
        x_future = np.arange(len(sub), len(sub) + days_ahead).reshape(-1, 1)
        preds = lr.predict(x_future)
        preds = preds.clip(min=0)
        future_dates = [sub["date"].max() + pd.Timedelta(days=i+1) for i in range(days_ahead)]
        return pd.DataFrame({"date": future_dates, "predicted_revenue": preds})

# ---------------------------
# 4) Anomaly detection
# ---------------------------
class AnomalyDetector:
    """
    Anomaly detection based on IsolationForest on residuals or raw features.
    Designed to find days with abnormal total revenue.
    """
    def __init__(self, model_path: str = "anomaly_if.joblib"):
        self.model_path = model_path
        self.model = None
        self.scaler = None

    def train(self, daily_df: pd.DataFrame):
        # Use features: revenue, 7d_ma, 30d_ma
        X = daily_df[["total_revenue", "rev_7d_ma", "rev_30d_ma"]].fillna(0)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        iforest = IsolationForest(contamination=0.02, random_state=0)
        iforest.fit(Xs)
        self.model = iforest
        joblib.dump({"model": iforest, "scaler": self.scaler}, self.model_path)
        print(f"[AnomalyDetector] Trained and saved to {self.model_path}")

    def load(self):
        if os.path.exists(self.model_path):
            obj = joblib.load(self.model_path)
            self.model = obj["model"]
            self.scaler = obj["scaler"]
            print(f"[AnomalyDetector] Loaded model from {self.model_path}")
            return True
        return False

    def detect(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        X = daily_df[["total_revenue", "rev_7d_ma", "rev_30d_ma"]].fillna(0)
        Xs = self.scaler.transform(X)
        scores = self.model.decision_function(Xs)
        is_anom = self.model.predict(Xs) == -1
        res = daily_df[["date", "total_revenue", "rev_7d_ma", "rev_30d_ma"]].copy()
        res["anomaly_score"] = scores
        res["is_anomaly"] = is_anom
        return res[res["is_anomaly"]].sort_values("date", ascending=False)

# ---------------------------
# 5) Segmentation (KMeans)
# ---------------------------
class Segmenter:
    def __init__(self):
        self.km = None
        self.enc = None

    def fit(self, df: pd.DataFrame, n_segments: int = 4):
        """
        Segment products by average revenue and profit.
        """
        prod = (
            df.groupby("product_name")
              .agg(avg_rev=("revenue","mean"), avg_profit=("profit","mean"), total_qty=("qty","sum"))
              .fillna(0)
              .reset_index()
        )
        X = prod[["avg_rev","avg_profit","total_qty"]]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        km = KMeans(n_clusters=n_segments, random_state=0)
        labels = km.fit_predict(Xs)
        prod["segment"] = labels
        self.km = km
        self.scaler = scaler
        self.segments_df = prod
        return prod

    def get_product_segment(self, product_name: str):
        if hasattr(self, "segments_df"):
            row = self.segments_df[self.segments_df["product_name"]==product_name]
            if row.empty: return None
            return int(row["segment"].values[0])
        return None

# ---------------------------
# 6) Agent toolbox (functions used by LLM or CLI)
# ---------------------------
class AgentTools:
    """
    Collection of functions (tools) that the conversational agent will call.
    These are pure functions that return structured results (dicts/strings) so
    they can be easily used by LLM wrappers or in the API.
    """
    def __init__(self, raw_df: pd.DataFrame):
        self.raw_df = raw_df.copy()
        self.daily = aggregate_daily_sales(self.raw_df)
        self.forecast_model = ForecastModel()
        self.anomaly_detector = AnomalyDetector()
        self.segmenter = Segmenter()

        # Try to load saved models; otherwise train fresh
        if not self.forecast_model.load():
            self.forecast_model.train(self.daily)
        if not self.anomaly_detector.load():
            self.anomaly_detector.train(self.daily)
        self.segmenter.fit(self.raw_df, n_segments=4)

        # Buffer for new incoming data to simulate self-learning
        self.new_data_buffer = []
        self.retrain_threshold = 5000  # when buffer reaches this rows -> retrain

    # Insight tools
    def top_products(self, top_n: int = 10, start_date: str = None, end_date: str = None):
        df = self.raw_df.copy()
        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["date"] <= pd.to_datetime(end_date)]
        agg = df.groupby(["product_name"]).agg(revenue=("revenue","sum"), qty=("qty","sum")).reset_index()
        agg = agg.sort_values("revenue", ascending=False).head(top_n)
        return agg.to_dict(orient="records")

    def revenue_by_region(self, start_date: str = None, end_date: str = None):
        df = self.raw_df.copy()
        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["date"] <= pd.to_datetime(end_date)]
        agg = df.groupby("region").agg(revenue=("revenue","sum"), profit=("profit","sum")).reset_index()
        agg = agg.sort_values("revenue", ascending=False)
        return agg.to_dict(orient="records")

    def forecast_total(self, n_days: int = 14):
        recent = self.daily.tail(60)
        preds = self.forecast_model.predict_next_days(recent, n_days=n_days)
        return preds.to_dict(orient="records")

    def forecast_group(self, group_field: str, group_value: str, days: int = 14):
        # group_field should be a column in raw_df e.g., "product_name" or "region"
        gts = self.raw_df[self.raw_df[group_field] == group_value][["date", "revenue"]]
        if gts.empty:
            return {"error": f"No data found for {group_field}={group_value}"}
        gts_agg = gts.groupby("date").agg(revenue=("revenue","sum")).reset_index()
        preds = self.forecast_model.simple_group_forecast(gts_agg, days_ahead=days)
        return preds.to_dict(orient="records")

    def detect_anomalies(self):
        anoms = self.anomaly_detector.detect(self.daily)
        return anoms.to_dict(orient="records")

    def explain_top_driver(self, start_date: str = None, end_date: str = None, top_k: int = 5):
        """
        Provide a simple heuristic explanation of what drove revenue in the period:
        - Top products
        - Top regions
        - Channels
        """
        df = self.raw_df.copy()
        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["date"] <= pd.to_datetime(end_date)]
        res = {}
        res["top_products"] = self.top_products(top_k, start_date, end_date)
        res["by_region"] = self.revenue_by_region(start_date, end_date)
        # channel breakdown
        ch = df.groupby("channel").agg(revenue=("revenue","sum")).reset_index().sort_values("revenue", ascending=False)
        res["by_channel"] = ch.to_dict(orient="records")
        return res

    def add_new_data(self, new_df: pd.DataFrame):
        """
        Add new transactions to the agent and attempt to retrain if buffer large.
        This simulates "self-learning/adaptive" behavior.
        """
        self.new_data_buffer.append(new_df)
        total_rows = sum([len(x) for x in self.new_data_buffer])
        print(f"[AgentTools] Buffered {total_rows} new rows (threshold {self.retrain_threshold})")
        if total_rows >= self.retrain_threshold:
            # merge all buffered data and retrain models
            merged = pd.concat(self.new_data_buffer, ignore_index=True)
            self.raw_df = pd.concat([self.raw_df, merged], ignore_index=True)
            self.daily = aggregate_daily_sales(self.raw_df)
            self.forecast_model.train(self.daily)
            self.anomaly_detector.train(self.daily)
            self.segmenter.fit(self.raw_df, n_segments=4)
            self.new_data_buffer = []
            return {"status": "retrained", "new_rows": total_rows}
        return {"status": "buffered", "new_rows": total_rows}

# ---------------------------
# 7) LLM / Conversational wrapper (optional)
# ---------------------------
class ConversationalAgent:
    """
    Optional LLM-backed conversational agent using LangChain + OpenAI.
    The agent wraps the AgentTools functions as callable tools.

    If langchain/OpenAI not available or no API key, a simple rule-based
    conversational handler is used instead.
    """
    def __init__(self, tools: AgentTools, openai_api_key: Optional[str] = None):
        self.tools = tools
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.langchain_available = LANGCHAIN_AVAILABLE and (self.openai_api_key is not None)
        self.memory = []  # simple session memory (list of Q/A)
        if self.langchain_available:
            # Initialize LLM and vectorstore for RAG if available
            self.embeddings = OpenAIEmbeddings(openai_api_key=self.openai_api_key)
            # Prepare small knowledge docs (e.g., aggregated weekly summaries)
            docs = self._prepare_knowledge_docs()
            # Build chroma vectorstore
            self.vectorstore = Chroma.from_texts([d["text"] for d in docs], embedding=self.embeddings)
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
            # Conversational chain
            self.chain = ConversationalRetrievalChain.from_llm(
                llm=OpenAI(openai_api_key=self.openai_api_key, temperature=0.1),
                retriever=self.retriever
            )
            print("[ConversationalAgent] LangChain+OpenAI enabled for RAG.")
        else:
            print("[ConversationalAgent] LangChain/OpenAI not available. Falling back to rule-based responder.")

    def _prepare_knowledge_docs(self):
        """
        Build short textual summaries for RAG from recent aggregated metrics.
        """
        daily = self.tools.daily
        last_30 = daily.tail(30)
        weekly = daily.tail(7)
        docs = [
            {"title": "30-day summary", "text": f"Last 30 days avg daily revenue {last_30['total_revenue'].mean():.2f}"},
            {"title": "7-day summary", "text": f"Last 7 days avg daily revenue {weekly['total_revenue'].mean():.2f}"},
        ]
        # also top 10 products
        tops = self.tools.top_products(10)
        txt = "Top products:\n" + "\n".join([f"{i+1}. {p['product_name']} - {p['revenue']:.2f}" for i,p in enumerate(tops)])
        docs.append({"title": "top_products", "text": txt})
        return docs

    def respond(self, query: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Main entry point for conversational queries.
        If LLM is available, uses RAG+chain; else uses rule-based tool invocation.
        """
        # Save to local memory for context
        self.memory.append({"query": query, "time": datetime.utcnow().isoformat()})
        # If LLM available, pass to the chain (which can use the retriever)
        if self.langchain_available:
            # The chain returns an answer string; we also optionally parse tool-like intents
            out = self.chain({"question": query, "chat_history": []})
            answer = out.get("answer", "")
            self.memory[-1]["answer"] = answer
            return {"answer": answer, "source": "llm_rag"}
        else:
            # Rule-based parsing: a small set of heuristics to pick tools
            q = query.lower()
            if "top product" in q or "best selling" in q or "top products" in q:
                n = 5
                # try to detect "top 10" etc.
                import re
                m = re.search(r"top (\d+)", q)
                if m:
                    n = int(m.group(1))
                data = self.tools.top_products(n)
                answer = f"Top {n} products by revenue:\n" + "\n".join([f"{i+1}. {r['product_name']} — {r['revenue']:.2f}" for i,r in enumerate(data)])
                return {"answer": answer, "source": "rule_top_products", "data": data}
            if "revenue by region" in q or ("by region" in q and "revenue" in q):
                data = self.tools.revenue_by_region()
                answer = "Revenue by region:\n" + "\n".join([f"{r['region']}: {r['revenue']:.2f}" for r in data])
                return {"answer": answer, "source": "rule_region", "data": data}
            if "forecast" in q or "predict" in q:
                # detect group vs global
                if "product" in q:
                    # try to detect product name
                    # naive extraction: look for 'product-XXXX' or 'product name'
                    import re
                    m = re.search(r"(product-\d+|product \d+)", q)
                    if m:
                        pname = m.group(1).replace(" ", "-")
                        data = self.tools.forecast_group("product_name", pname, days=14)
                        answer = f"Forecast for {pname} (14 days):\n" + "\n".join([f"{r['date'].strftime('%Y-%m-%d')}: {r['predicted_revenue']:.2f}" for r in data])
                        return {"answer": answer, "source": "rule_forecast_product", "data": data}
                # else global
                preds = self.tools.forecast_total(n_days=14)
                answer = "Global revenue forecast (next 14 days):\n" + "\n".join([f"{r['date'].strftime('%Y-%m-%d')}: {r['predicted_revenue']:.2f}" for r in preds])
                return {"answer": answer, "source": "rule_forecast_global", "data": preds}
            if "anomaly" in q or "abnormal" in q or "outlier" in q:
                anoms = self.tools.detect_anomalies()
                if not anoms:
                    return {"answer": "No anomalies detected recently.", "source": "rule_anomaly", "data": []}
                answer = "Anomalous days:\n" + "\n".join([f"{a['date'].strftime('%Y-%m-%d')}: revenue {a['total_revenue']:.2f}, score {a['anomaly_score']:.3f}" for a in anoms])
                return {"answer": answer, "source": "rule_anomaly", "data": anoms}
            # fallback
            return {"answer": "Sorry, I couldn't parse your question. Try asking: 'Top products', 'Revenue by region', 'Forecast next 14 days', or 'Detect anomalies'.", "source": "rule_fallback"}

# ---------------------------
# 8) FastAPI wrapper
# ---------------------------
app = FastAPI(title="Sales AI Agent (Demo)")

# Pydantic request models
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

class NewDataRequest(BaseModel):
    data: List[Dict[str, Any]]  # list of transaction dicts

# Create initial data and agent
print("[main] Generating demo data...")
demo_df = generate_demo_sales_data(start_date="2023-01-01", end_date="2024-12-31", n_products=30)
tools = AgentTools(demo_df)
agent = ConversationalAgent(tools)

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": {"forecast": bool(tools.forecast_model.model), "anomaly": bool(tools.anomaly_detector.model)}}

@app.post("/query")
def query(req: QueryRequest):
    q = req.query
    try:
        res = agent.respond(q, session_id=req.session_id)
        return {"query": q, "response": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_data")
def add_data(req: NewDataRequest):
    """
    Endpoint to add new transactions (list of dicts). This simulates new daily data ingestion.
    Call with a JSON array of transaction objects similar to demo_df records.
    """
    try:
        new_df = pd.DataFrame(req.data)
        # ensure date column parse
        new_df["date"] = pd.to_datetime(new_df["date"])
        res = tools.add_new_data(new_df)
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/top_products")
def api_top_products(n: int = 10):
    return {"top_products": tools.top_products(n)}

@app.get("/revenue_by_region")
def api_revenue_by_region():
    return {"by_region": tools.revenue_by_region()}

@app.get("/forecast_total")
def api_forecast_total(days: int = 14):
    return {"forecast": tools.forecast_total(n_days=days)}

@app.get("/detect_anomalies")
def api_detect_anomalies():
    return {"anomalies": tools.detect_anomalies()}

# ---------------------------
# 9) Command-line interactive mode
# ---------------------------
def cli_loop(agent: ConversationalAgent):
    print("Sales AI Agent CLI — ask questions like 'Top products', 'Revenue by region', 'Forecast next 14 days', 'Detect anomalies'. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit","quit"):
            print("Bye.")
            break
        out = agent.respond(q)
        print("\nAgent:", out.get("answer") if isinstance(out, dict) else out)

# ---------------------------
# 10) If run as script / CLI / server / UI
# ---------------------------
if __name__ == "__main__":
    import os
    import argparse
    import subprocess
    import sys

    # Default mode from environment or CLI
    default_mode = os.environ.get("SALES_AGENT_MODE", "cli")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["cli", "server", "ui"],
        default=default_mode,
        help="Run the Sales AI Agent: CLI, FastAPI server, or Streamlit UI."
    )
    args, unknown = parser.parse_known_args()  # ignore unknown args (Streamlit passes extra flags)

    mode = args.mode

    if mode == "cli":
        cli_loop(agent)

    elif mode == "server":
        print("Starting FastAPI server...")
        print("Run this command in terminal:")
        print("uvicorn sales_agent:app --reload --port 8000")

    elif mode == "ui":
        # Launch Streamlit UI in same environment
        try:
            import streamlit as st
        except ImportError:
            print("Streamlit not installed. Install with `pip install streamlit`")
            sys.exit(1)

        # Call Streamlit to run this script
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
