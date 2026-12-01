-- Reference schema (PostgreSQL). docker-compose runs this on first start;
-- the API also creates the same tables through SQLAlchemy.
CREATE TABLE IF NOT EXISTS experiments (
    id         SERIAL PRIMARY KEY,
    name       VARCHAR(100) UNIQUE NOT NULL,
    model      VARCHAR(100) NOT NULL,
    dataset    VARCHAR(100) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS runs (
    id            SERIAL PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    accuracy      DOUBLE PRECISION NOT NULL CHECK (accuracy BETWEEN 0 AND 1),
    loss          DOUBLE PRECISION NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);

-- Example query: best accuracy per experiment
-- SELECT e.name, COUNT(r.id) AS runs, MAX(r.accuracy) AS best_accuracy
-- FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id
-- GROUP BY e.id ORDER BY best_accuracy DESC NULLS LAST;
