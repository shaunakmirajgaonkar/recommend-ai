# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in RecommendAI, please report it
privately rather than opening a public issue. Contact the repository owner
directly via GitHub.

## Scope and local-first design

RecommendAI is designed to run entirely locally:
- All ML (collaborative filtering, content-based filtering) runs via
  scikit-learn on-device - no external API calls.
- MLflow experiment tracking is local file-based, no cloud.
- Redis caching and Kafka event streaming are both optional and degrade
  gracefully if not running - no functionality is lost, only caching/streaming.
- The relational database (SQLite by default, Postgres-ready) is local.

Known considerations:
- This application has no built-in authentication layer, by design, for
  local single-user use. Do not expose its API directly to the public
  internet without adding an auth layer in front of it.
- The synthetic data generator (`app/data/seed_data.py`) is for local
  development/demo only.
