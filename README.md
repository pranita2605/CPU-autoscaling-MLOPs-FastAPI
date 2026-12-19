# CPU Autoscaling Model: Safe Nightly Retraining and Serving

A small MLOps project. A model predicts server CPU from traffic, so the autoscaler can add servers before they overload.

## What it does
1. **Nightly pipeline** (`pipeline.py`) retrains the model on the day's data, with two safety checks:
   - **Raw check:** any impossible CPU reading (0 or below, above 100) stops the run, alerts engineers and keeps the live version.
   - **Quality gate:** the new model sits a fixed, trusted exam. If it misses by more than 1 point over the live model, it is rejected, engineers are alerted and the live version stays.
2. **MLflow registry** stores every version. The `production` alias marks the live one.
3. **FastAPI service** (`app.py`) serves the production model: `/health`, `/predict`, `/reload`.
4. **Autoscaler** (`autoscaler.py`) calls `/predict` and adds a server when predicted CPU is above 80%.

## Project layout
| File | Purpose |
|---|---|
| `config.py` | Shared settings: model name, exam set, thresholds |
| `bootstrap.py` | One-time: train version 1 and put it live |
| `pipeline.py` | Nightly retraining with raw check and quality gate |
| `app.py` | FastAPI service serving the live model |
| `autoscaler.py` | Pretend autoscaler that calls the API |
| `data/` | Example nightly data, including a glitch night and a stuck-sensor night |

## How to run
```bash
pip install -r requirements.txt
python bootstrap.py                              # version 1 live
python pipeline.py data/night1_normal.csv        # PASS, version 2 live
python pipeline.py data/night2_glitch.csv        # bad rows, alert, hold
python pipeline.py data/night3_stuck_sensor.csv  # gate FAIL, alert, hold
uvicorn app:app --port 8000                      # serve the live model
python autoscaler.py                             # in a second terminal
```

## Design decision
When bad data appears, the pipeline **pauses and alerts** instead of dropping the bad rows and training on the rest. A broken source makes the remaining data untrustworthy too, so staying on the last good version is safer.

## Next steps
Docker image for the API, CI/CD (GitHub Actions or Jenkins), Kubernetes deployment, Prometheus and Grafana monitoring, DVC for data versioning.
