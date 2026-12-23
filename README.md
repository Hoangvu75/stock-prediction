# Stock Prediction MLOps

A production-style MLOps system that forecasts 5-session returns for the stocks in Vietnam's VN30 index.
It runs on Kubernetes and is deployed entirely through GitOps.

The model is deliberately simple. The focus is the system around it: data validation, versioning,
automated training, canary releases, monitoring and retraining.

> **Status:** Phase 1, building the model locally. Price ingestion, validation, features and baseline evaluation with MLflow tracking work; nothing is deployed yet.
>
> This is a learning project, not investment advice.

## Planned architecture

```mermaid
flowchart LR
    src[Price sources] --> ingest

    subgraph argo[Argo Workflows]
        ingest --> validate[Validate<br/>Pandera] --> features
        features --> predict[Batch predict]
        features --> train[Train + tune<br/>LightGBM, Optuna]
    end

    ingest --> s3[(SeaweedFS + DVC)]
    predict --> pg[(PostgreSQL)]
    train --> mlflow[MLflow registry]
    mlflow -->|passes quality gate| pr[Pull request<br/>to GitOps repo]
    pr -->|merge| cd[Argo CD] -->|canary| kserve[KServe]
    user[User] --> gw[Cilium Gateway] --> api[FastAPI] --> kserve
    api --> pg
```

## Design principles

1. **Git decides which model is live.** Pipelines never deploy; they open a pull request. Rollback is `git revert`.
2. **One feature package** is shared by training, batch prediction and the API, which prevents training/serving skew.
3. **Every model is traceable** to a Git commit, an image digest and a DVC data version.
4. **Pipelines are idempotent.** Re-running a day gives the same result.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pre-commit install
uv run stock-prediction ingest                  # DNSE, the primary source
uv run stock-prediction ingest --source yahoo   # for cross-checking only
uv run stock-prediction compare
uv run stock-prediction validate                # writes data/validated/, or fails with a report
uv run stock-prediction features                # writes features and the target to data/features/
uv run stock-prediction evaluate                # walk-forward scores of the baselines, recorded in MLflow
```

To browse the recorded evaluations, start MLflow and open <http://localhost:5000>. The variable turns off
background workers that this project does not need, which saves about 2 GB of memory.

```sh
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1
```

Everything under `data/` stays on your machine and is never committed. Yahoo data is for personal use only.

## Repositories

| Repository | Contents |
|---|---|
| `stock-prediction` (this one) | Python code, tests, container images, CI |
| [`stock-prediction-gitops`](https://github.com/Hoangvu75/stock-prediction-gitops) | Desired state of the cluster, synced by Argo CD |

The full roadmap, tool choices and their reasons are in [docs/PLAN.md](docs/PLAN.md) (Vietnamese).
