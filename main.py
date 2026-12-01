"""ExpTrack - ML experiment tracker.

PostgreSQL  -> structured, relational data (experiments, runs, metrics)
MongoDB     -> flexible, schema-less data (hyperparameters, per-epoch curves, notes)
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pymongo import MongoClient
from sqlalchemy import DateTime, ForeignKey, String, create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://exptrack:exptrack@localhost:5432/exptrack"
)
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")

engine = create_engine(DATABASE_URL)
run_logs = MongoClient(MONGO_URL)["exptrack"]["run_logs"]


def now():
    return datetime.now(timezone.utc)


# ---------- PostgreSQL models ----------
class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    model: Mapped[str] = mapped_column(String(100))
    dataset: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    accuracy: Mapped[float]
    loss: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


# ---------- Request schemas ----------
class ExperimentIn(BaseModel):
    name: str
    model: str
    dataset: str


class RunIn(BaseModel):
    accuracy: float = Field(ge=0, le=1)
    loss: float = Field(ge=0)
    hyperparams: dict = {}          # e.g. {"lr": 0.001, "batch_size": 32}
    epoch_metrics: list[dict] = []  # e.g. [{"epoch": 1, "val_acc": 0.71}, ...]
    notes: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    run_logs.create_index("run_id", unique=True)
    yield


app = FastAPI(title="ExpTrack", lifespan=lifespan)


# ---------- Endpoints ----------
@app.post("/experiments", status_code=201)
def create_experiment(body: ExperimentIn):
    with Session(engine) as s:
        exp = Experiment(**body.model_dump())
        s.add(exp)
        try:
            s.commit()
        except IntegrityError:
            raise HTTPException(409, "Experiment name already exists")
        return {"id": exp.id, **body.model_dump()}


@app.get("/experiments")
def list_experiments():
    """SQL JOIN + GROUP BY: run count and best accuracy per experiment."""
    stmt = (
        select(
            Experiment.id,
            Experiment.name,
            Experiment.model,
            func.count(Run.id).label("runs"),
            func.max(Run.accuracy).label("best_accuracy"),
        )
        .select_from(Experiment)
        .join(Run, Run.experiment_id == Experiment.id, isouter=True)
        .group_by(Experiment.id)
        .order_by(Experiment.id)
    )
    with Session(engine) as s:
        return [r._asdict() for r in s.execute(stmt)]


@app.post("/experiments/{exp_id}/runs", status_code=201)
def create_run(exp_id: int, body: RunIn):
    """Metrics go to PostgreSQL, the flexible details go to MongoDB."""
    with Session(engine) as s:
        if not s.get(Experiment, exp_id):
            raise HTTPException(404, "Experiment not found")
        run = Run(experiment_id=exp_id, accuracy=body.accuracy, loss=body.loss)
        s.add(run)
        s.commit()
        run_id = run.id
    run_logs.insert_one(
        {
            "run_id": run_id,
            "hyperparams": body.hyperparams,
            "epoch_metrics": body.epoch_metrics,
            "notes": body.notes,
        }
    )
    return {"run_id": run_id}


@app.get("/runs/{run_id}")
def get_run(run_id: int):
    """Combines a PostgreSQL row with its MongoDB document."""
    with Session(engine) as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        data = {
            "run_id": run.id,
            "experiment_id": run.experiment_id,
            "accuracy": run.accuracy,
            "loss": run.loss,
            "created_at": run.created_at,
        }
    data["details"] = run_logs.find_one({"run_id": run_id}, {"_id": 0, "run_id": 0}) or {}
    return data


@app.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: int):
    """Removes the run from PostgreSQL and its log document from MongoDB."""
    with Session(engine) as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        s.delete(run)
        s.commit()
    run_logs.delete_one({"run_id": run_id})


@app.get("/experiments/{exp_id}/leaderboard")
def leaderboard(exp_id: int, top: int = 5):
    stmt = (
        select(Run.id, Run.accuracy, Run.loss)
        .where(Run.experiment_id == exp_id)
        .order_by(Run.accuracy.desc())
        .limit(top)
    )
    with Session(engine) as s:
        return [r._asdict() for r in s.execute(stmt)]


@app.get("/stats/learning-rates")
def learning_rate_stats():
    """MongoDB aggregation pipeline: how many runs used each learning rate."""
    return list(
        run_logs.aggregate(
            [
                {"$group": {"_id": "$hyperparams.lr", "runs": {"$sum": 1}}},
                {"$project": {"_id": 0, "lr": "$_id", "runs": 1}},
                {"$sort": {"runs": -1}},
            ]
        )
    )