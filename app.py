"""Grocery recommender API.

GET /recommend/{user_id}?k=10  -> top-k products the shopper is most likely to buy again
GET /sample-users              -> a few real shopper IDs to try
GET /health                    -> quick check that the app is alive
"""
import json
import os
import random
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

ART = Path(__file__).parent / os.environ.get("ART_DIR", "artifacts")

# ---- load everything once, when the app starts ----
FEATURES = json.loads((ART / "features.json").read_text())
model = joblib.load(ART / "model.joblib")
serve = pd.read_parquet(ART / "serve_features.parquet").set_index("user_id").sort_index()
products = (pd.read_csv(ART / "products.csv")
            .set_index("product_id")[["product_name", "aisle", "department"]]
            .to_dict("index"))
popular = pd.read_csv(ART / "popular.csv")
USER_IDS = serve.index.unique().tolist()

app = FastAPI(title="Grocery Recommender", version="1.0")
@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")

class Item(BaseModel):
    rank: int
    product_id: int
    product_name: str
    aisle: str
    department: str
    score: float | None = None               # chance she buys it again (None for the popular list)
    times_bought: int | None = None          # how often she bought it before
    orders_since_last: int | None = None     # how many orders ago she last bought it


class Recommendations(BaseModel):
    user_id: int
    source: str                              # "model" or "popular_fallback"
    items: list[Item]


def describe(pid) -> dict:
    info = products.get(int(pid), {})
    return {"product_name": str(info.get("product_name", "unknown")),
            "aisle": str(info.get("aisle", "unknown")),
            "department": str(info.get("department", "unknown"))}


@app.get("/health")
def health():
    return {"status": "ok", "shoppers": len(USER_IDS), "products": len(products)}


@app.get("/sample-users")
def sample_users(n: int = Query(5, ge=1, le=20)):
    return {"user_ids": random.sample(USER_IDS, n)}


@app.get("/recommend/{user_id}", response_model=Recommendations)
def recommend(user_id: int, k: int = Query(10, ge=1, le=50)):
    if user_id not in serve.index:
        # new shopper: no history yet, so show what is popular
        items = [Item(rank=i + 1, product_id=int(p), **describe(p))
                 for i, p in enumerate(popular["product_id"].head(k))]
        return Recommendations(user_id=user_id, source="popular_fallback", items=items)

    rows = serve.loc[[user_id]]                          # all products she bought before
    scores = model.predict_proba(rows[FEATURES])[:, 1]   # chance of buying each one again
    top = rows.assign(score=scores).sort_values("score", ascending=False).head(k)
    items = [Item(rank=i + 1, product_id=int(r.product_id), **describe(r.product_id),
                  score=round(float(r.score), 4),
                  times_bought=int(r.times_bought),
                  orders_since_last=int(r.orders_since))
             for i, r in enumerate(top.reset_index().itertuples())]
    return Recommendations(user_id=user_id, source="model", items=items)