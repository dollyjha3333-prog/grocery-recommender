"""Make a small demo copy of the data for the live website (30 shoppers)."""
import shutil
from pathlib import Path

import pandas as pd

SRC = Path("artifacts")
DST = Path("demo_data")
DST.mkdir(exist_ok=True)

serve = pd.read_parquet(SRC / "serve_features.parquet")
users = sorted(serve["user_id"].unique())
step = max(len(users) // 30, 1)
demo_users = users[::step][:30]                       # 30 shoppers spread across the list
small = serve[serve["user_id"].isin(demo_users)]

products = pd.read_csv(SRC / "products.csv")
popular = pd.read_csv(SRC / "popular.csv")
keep_ids = set(small["product_id"]) | set(popular["product_id"])
products = products[products["product_id"].isin(keep_ids)]

small.to_parquet(DST / "serve_features.parquet", index=False)
products.to_csv(DST / "products.csv", index=False)
popular.to_csv(DST / "popular.csv", index=False)
shutil.copy(SRC / "model.joblib", DST / "model.joblib")
shutil.copy(SRC / "features.json", DST / "features.json")
print(len(demo_users), "shoppers,", len(small), "rows,", len(products), "products")