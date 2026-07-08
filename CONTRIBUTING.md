# Contributing to RecommendAI

Thanks for your interest in improving RecommendAI.

## Development setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Before submitting changes

- Run `python3 -m py_compile app/*.py app/ml/*.py app/services/*.py app/data/*.py app/routers/*.py` to confirm everything compiles.
- Test end to end through the web UI (`http://127.0.0.1:8001`): seed data, train models, get recommendations, log interactions, check A/B results, run a drift check.
- If you change anything in the hybrid ranking logic (`app/ml/hybrid_ranking.py`) or the training baseline (`app/services/training_service.py`), verify drift detection still reports "no drift" on a freshly-trained, non-drifted model.

## Code style

- Keep ML logic (`app/ml/`) separate from service/orchestration logic (`app/services/`).
- Any logic used both at training time and at live-serving time belongs in a shared module imported by both, never duplicated.

## Reporting issues

Open a GitHub issue with steps to reproduce, expected vs actual behavior, and whether Redis/Kafka were running.
