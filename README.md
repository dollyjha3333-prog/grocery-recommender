# Grocery Recommender

Recommends 10 products a shopper is likely to buy in their next grocery order, using their past Instacart orders. Built end to end: raw data, PySpark feature engineering, model training, a REST API, Docker and a live deployment.

**Live demo:** https://grocery-recommender-b0sq.onrender.com
Open the link, expand `GET /sample-users`, click *Try it out*, copy an ID, then paste it into `GET /recommend/{user_id}`.
The demo runs on a free server that sleeps when idle, so the first visit can take about a minute. It holds 30 sample shoppers only.

## The problem

Given everything a shopper bought before, which 10 products will be in their next order?

**How I tested it:** for each of 20,620 shoppers I hid their last order, recommended 10 products using only earlier orders, and checked how many of those 10 were really bought. Metrics: precision@10, recall@10 and NDCG@10.

## Data

[Instacart Online Grocery Shopping Dataset 2017](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis) (3.4M orders, about 50,000 products).
I used a sample of 20,620 shoppers (user ID divisible by 10), which is 3.27M order lines.

The full dataset is not in this repo, because of Instacart's dataset terms. `demo_data/` holds model features and product names for only 30 shoppers, so the live demo works.

What the data showed:
- About 59% of what people buy has been bought by them before.
- 59.18% of the hidden last-order items were repeats. The other 41% are new items.
- The average basket has about 10 items.

## Results

K = 10, 20,620 shoppers, last order hidden.

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Most popular products overall | 0.0714 | 0.0697 | 0.0970 |
| ALS collaborative filtering (rank 32) | 0.0791 | 0.0966 | 0.1111 |
| Buy it again (rank past items by how often bought) | 0.2773 | 0.3373 | 0.4035 |
| Buy it again, ALS fills empty slots | 0.2778 | 0.3386 | 0.4042 |
| Gradient boosting, 7 clues | 0.2954 | 0.3553 | 0.4272 |
| **Gradient boosting, 13 clues (deployed)** | **0.2992** | **0.3587** | **0.4332** |
| PyTorch embedding model | 0.2982 | 0.3577 | 0.4314 |

What I learned:
- Re-recommending past purchases is about 4x better than recommending popular items.
- ALS did not beat "most popular" for finding new items (0.0174 vs 0.0169 precision), so I kept it only as a filler.
- Swapping some buy-again slots for ALS items made results worse.
- The boosted model beats buy-it-again by about 6 to 8%. I have not yet measured the noise on that gap (see next steps).
- Gradient boosting and PyTorch are tied (gap of about 0.001). I deployed gradient boosting because it is simpler, as accurate and needs no large PyTorch install.

## How it works

1. **Features (PySpark on Databricks).** For each shopper and each product they bought before, 13 clues: times bought, orders since last purchase, average gap between purchases, share of their orders, shopper basket size, how popular the product is, and others.
2. **No peeking.** Training data uses history up to the second-to-last order and the label is the next order. Test data uses history up to the last-but-one order and the label is the final order.
3. **Model (scikit-learn).** `HistGradientBoostingClassifier` scores the chance that a shopper buys each past product again (AUC 0.83). The top 10 become the recommendation.
4. **PyTorch comparison.** A small neural network with a 16-number embedding per product, trained on the same clues.
5. **Serving.** FastAPI app, packaged with Docker, deployed on Render.

## API

| Endpoint | What it does |
|---|---|
| `GET /recommend/{user_id}?k=10` | Top-k products with score, times bought and orders since last bought |
| `GET /sample-users` | A few real shopper IDs to try |
| `GET /health` | Quick check that the app is alive |

Unknown shoppers get the 50 most popular products as a fallback.

## Run it locally

```
pip install -r requirements.txt
# Windows PowerShell:  $env:ART_DIR = "demo_data"
# macOS / Linux:       export ART_DIR=demo_data
python -m uvicorn app:app --port 8000
```

Then open http://127.0.0.1:8000/docs. The model was trained with scikit-learn 1.6.1, so that version is pinned.

## Limitations

- It only recommends products a shopper bought before. Shoppers with few past products get fewer than 10 items, and the 41% of new-item purchases are not covered.
- One train/test split, no confidence intervals yet.
- Trained on a 10% sample of shoppers.
- The live demo has 30 shoppers and sleeps when idle (free hosting).

## Next steps

- Bootstrap confidence intervals for the model comparison.
- Error analysis by shopper type (few orders vs many, new vs repeat items).
- Fill empty slots with popular or ALS items so every shopper gets 10 results.
- Retrain on two time points together.
- Add tests, and add the Databricks notebook export.

## Credit

Data: The Instacart Online Grocery Shopping Dataset 2017, accessed from https://www.instacart.com/datasets/grocery-shopping-2017.