# ExpTrack - ML Experiment Tracker (PostgreSQL + MongoDB)

A REST API for logging machine-learning experiments and comparing their runs.
It uses **two databases, each for what it does best**:

| Database   | Stores | Why |
|------------|--------|-----|
| PostgreSQL | `experiments` and `runs` tables (accuracy, loss, timestamps) | Structured data, foreign keys, JOINs and aggregations |
| MongoDB    | Per-run hyperparameters, epoch-by-epoch curves, notes | Every model has different hyperparameters, so a flexible schema fits |

**Stack:** Python, FastAPI, SQLAlchemy 2.0, PyMongo, Docker Compose

## Demo

`GET /runs/1` returns the PostgreSQL row (accuracy, loss, timestamps) together with the MongoDB document (`details`) in one response:

![GET /runs/1 combining PostgreSQL and MongoDB data](demo.png)

## Run it

```bash
git clone https://github.com/KislayDubey29/exptrack.git && cd exptrack
docker compose up -d                      # starts PostgreSQL + MongoDB
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://localhost:8000/docs for interactive API docs.

## Try it

```bash
curl -X POST localhost:8000/experiments -H "Content-Type: application/json" \
  -d '{"name":"resnet-cifar","model":"ResNet18","dataset":"CIFAR-10"}'

curl -X POST localhost:8000/experiments/1/runs -H "Content-Type: application/json" \
  -d '{"accuracy":0.91,"loss":0.28,"hyperparams":{"lr":0.001,"batch_size":64},
       "epoch_metrics":[{"epoch":1,"val_acc":0.72},{"epoch":2,"val_acc":0.85}],"notes":"Adam"}'

curl localhost:8000/experiments                  # SQL JOIN + GROUP BY
curl localhost:8000/runs/1                       # PostgreSQL row + MongoDB document
curl localhost:8000/experiments/1/leaderboard    #