# Changelog

## [1.0.0] - 2026-07-08

### Added
- Initial release: synthetic data seeding, collaborative filtering
  (TruncatedSVD matrix factorization), content-based filtering (TF-IDF +
  cosine similarity), hybrid ranking, recommendation explainability,
  real-time interaction logging with cache invalidation, A/B testing,
  and model drift monitoring.
- FastAPI backend, MLflow experiment tracking, Redis caching (optional),
  Kafka event streaming (optional), SQLite/Postgres database.
- Single-page dashboard frontend.

### Fixed
- **A/B group assignment mismatch**: unified under `app/ab_group.py` so the
  displayed group always matches the group actually used to serve
  recommendations.
- **Drift detection - scale mismatch**: baseline and live monitoring now
  both use raw 1-5 scale CF predictions (`raw_cf_score`), not a mix of
  normalized and raw scales.
- **Drift detection - selection-method mismatch**: baseline and live
  monitoring now both use the same shared `app/ml/hybrid_ranking.py`
  function, not different selection methods.
- **Drift detection - A/B composition mismatch**: baseline now assigns each
  sampled user their real A/B group weights, matching the ~50/50
  control/treatment mix seen in real live traffic.
