# RecommendAI — Local AI Recommendation Platform

A fully local, production-style recommendation platform: collaborative
filtering (matrix factorization), content-based filtering (TF-IDF), hybrid
ranking, real-time updates, A/B testing, recommendation explainability, and
model drift monitoring. No cloud APIs required for the core ML.

## Stack
- **API**: FastAPI
- **ML**: scikit-learn (TruncatedSVD for collaborative filtering, TF-IDF +
  cosine similarity for content-based filtering)
- **Experiment tracking**: MLflow (local file-based tracking)
- **Caching**: Redis (optional — degrades gracefully if not running)
- **Streaming**: Apache Kafka (optional — degrades gracefully if not running)
- **Database**: SQLite by default, Postgres-ready via Docker Compose
- **Frontend**: single-page HTML/JS dashboard, no build step

## 1. Setup

```bash
cd recommend_ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Defaults already point at local SQLite, no Redis/Kafka required to start.
```

## 2. Run

```bash
uvicorn app.main:app --reload --port 8001
```

Open **http://localhost:8001**.

If port 8001 is in use:
```bash
lsof -ti:8001 | xargs kill -9
```

## 3. Using the platform

1. **Data & Seeding tab** → click "Seed Dataset". This generates synthetic
   users and items with real latent taste structure (not pure noise), so
   the ML models have genuine signal to learn from.
2. **Train Models tab** → click "Train Models Now". Trains collaborative
   filtering + content-based models on the seeded interactions, evaluates
   on a held-out split (RMSE, Precision@K, Recall@K), and logs everything
   to MLflow.
3. **Get Recommendations tab** → enter a user (e.g. `user_0001`), pick a
   strategy (hybrid / collaborative / content), and get ranked
   recommendations with human-readable explanations for each one.
4. **Log Interaction tab** → simulate a real-time event (view/click/rating/
   purchase). This immediately invalidates that user's cached
   recommendations, so their next request recomputes fresh results.
5. **A/B Test Results tab** → users are deterministically hash-assigned to
   control (standard hybrid weights) or treatment (content-weighted hybrid)
   groups. This tab shows click-through rate and lift between the two.
6. **Model Monitoring tab** → run a drift check: compares the current
   window of served recommendation scores against the training-time
   baseline distribution via the Kolmogorov-Smirnov test, flagging when
   retraining may be needed.

## 4. Optional: Postgres, Redis, Kafka via Docker

```bash
docker compose up -d postgres redis
# then in .env:
# DATABASE_URL=postgresql://recai:recai@localhost:5432/recommend_ai
```

For real-time event streaming via Kafka:
```bash
docker compose up -d zookeeper kafka
# then in .env: KAFKA_ENABLED=true
```

Or run the whole stack in Docker:
```bash
docker compose up --build
```

**Everything works without Redis/Kafka** — the app detects their absence at
startup and degrades gracefully (no caching, no streaming, but full
functionality otherwise). Check `/api/monitor/status` or the Model
Monitoring tab to see what's currently connected.

## Project layout

```
recommend_ai/
├── app/
│   ├── main.py                    # FastAPI app + router wiring
│   ├── config.py                  # env-based settings
│   ├── database.py                # SQLAlchemy session/engine
│   ├── models.py                  # ORM models
│   ├── cache.py                   # Redis wrapper (graceful degradation)
│   ├── kafka_producer.py          # Kafka wrapper (graceful degradation)
│   ├── data/seed_data.py          # synthetic dataset generator
│   ├── ml/
│   │   ├── matrix_factorization.py    # collaborative filtering (TruncatedSVD)
│   │   ├── content_based.py           # TF-IDF + cosine similarity
│   │   └── metrics.py                 # RMSE, Precision@K, Recall@K
│   ├── services/
│   │   ├── model_registry.py          # in-memory trained model singleton
│   │   ├── training_service.py        # trains + evaluates + logs to MLflow
│   │   ├── recommender_service.py     # hybrid ranking + explainability
│   │   ├── interaction_service.py     # real-time event logging + cache invalidation
│   │   ├── abtest_service.py          # A/B outcome analysis
│   │   └── monitor_service.py         # KS-test drift detection
│   └── routers/                   # FastAPI endpoints per feature
├── frontend/index.html            # single-page dashboard
├── requirements.txt
├── docker-compose.yml              # postgres + redis + kafka + zookeeper
├── Dockerfile
└── .env.example
```

## How the ML actually works

- **Collaborative filtering**: builds a sparse user-item ratings matrix,
  mean-centers it, and factorizes it via TruncatedSVD into user and item
  latent factor vectors. Recommendation score = dot product of a user's
  vector with an item's vector, plus the global mean.
- **Content-based filtering**: concatenates each item's title, category,
  tags, and description into a single text blob, vectorizes with TF-IDF,
  and computes pairwise cosine similarity. Recommends items similar to
  what a user has already engaged with — this is what lets the platform
  recommend reasonably even for items with zero interactions yet.
- **Hybrid**: normalizes both components to 0-1 and combines them with
  configurable weights (`HYBRID_CF_WEIGHT` / `HYBRID_CB_WEIGHT` in `.env`).
- **Explainability**: for each recommendation, finds the most similar
  previously-rated item in latent space (collaborative) and/or the most
  similar previously-engaged item by content (content-based), and turns
  that into a plain-English explanation.
- **A/B testing**: users are deterministically hash-assigned (MD5 of their
  ID mod 100) so the same user always lands in the same group without
  needing a stored flag. Every served recommendation is logged, and
  subsequent clicks are attributed back to it for CTR comparison.
- **Drift monitoring**: the distribution of prediction scores at training
  time is stored as a baseline. Periodically, the distribution of recently
  served scores is compared against that baseline via the two-sample
  Kolmogorov-Smirnov test — a statistically grounded way to detect when
  live behavior has diverged enough to warrant retraining.

## Extending

- Add a deep learning model (e.g. a simple neural collaborative filtering
  model in PyTorch) by adding `app/ml/neural_cf.py` following the same
  `fit()` / `recommend_for_user()` interface as `CollaborativeFilteringModel`,
  then wire it into `model_registry.py` and `training_service.py`.
- Swap the synthetic dataset for a real one (e.g. MovieLens) by replacing
  `app/data/seed_data.py` with a loader for your actual CSV/dataset — the
  rest of the pipeline (training, serving, monitoring) doesn't need to change.
- Add more interaction types or A/B test variants by extending
  `recommender_service.py`'s weight logic and `abtest_service.py`'s grouping.
