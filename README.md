# Stock Prediction MLOps

A production-style MLOps system that forecasts 5-session returns for the stocks in Vietnam's VN30 index.
It runs on Kubernetes and is deployed entirely through GitOps.

The model is deliberately simple. The focus is the system around it: data validation, versioning,
automated training, canary releases, monitoring and retraining.

> **Status:** All 8 phases are done: the pipeline runs locally from price ingestion to predictions, and a local Kubernetes cluster runs MLflow, Vault, database backups and monitoring through GitOps. Pipelines in the cluster predict every trading day, fill in the sessions they missed, and train a new model every weekend. KServe serves the model over HTTP, PostgreSQL holds the latest features, and an API answers with the prediction of a stock symbol and records every answer. A pull request chooses the model in production, after staging has checked it, and a new model can answer a share of the requests first. The weekly pipeline opens that pull request itself and compares the new model with the current one, but only a person can merge it. Every evening the pipeline scores the predictions whose real prices are known by now, and computes each answer of the API again to check that both say the same. It also compares the features of each evening with the ones that the model learned from, to notice when the data drifts, and draws both with Evidently. Alerts tell when the features are old or broken, when the market has changed, and when the API fails, and each one names what to do. Training early after such a change was measured on eight years and brought nothing, so the weekly schedule stays. Two practice incidents, each solved from its symptoms alone, led to a database that refuses features which the pipeline did not predict, and to a pipeline that predicts only with the model version approved in Git. Every model version carries a model card, the cluster runs only images that the CI signed, network rules admit only the callers each service needs, and the API keeps answering when a pod or the database is lost. The same features also ran through Feast on a developer's machine: the numbers are identical, and the feature store built here stays. Every evening a language model on the local graphics card reads the news and quotes the article that may explain each large move. It is graded on questions with known answers, CI refuses a change that lowers its score, and each answer keeps a trace in MLflow, where a reader can mark it as wrong.
>
> The model ranked stocks slightly better than chance on 2022–2025, but showed no skill in the final check on 2026 ([details](docs/notes/backtest.md), Vietnamese).
>
> This is a learning project, not investment advice.

## Planned architecture

![Architecture: daily and training pipelines, serving, GitOps delivery and platform services on Kubernetes](docs/architecture.svg)

1. After the market closes, Argo Workflows downloads the day's prices.
2. Pandera checks them. Bad data stops the run before anything is written.
3. One shared package computes the features.
4. Batch predictions go to PostgreSQL.
5. Every week, or when a person starts it, training runs on a dataset that DVC freezes in Cloudflare R2.
6. MLflow registers every trained model. Only one that passes the quality gate may go further.
7. The pipeline opens a pull request with the new model version. It never deploys by itself.
8. After the merge, Argo CD rolls the model out on KServe: staging checks it, then production follows. A share of
   the requests can go to it first.
9. Users call the API, which reads the latest features from PostgreSQL and logs each prediction there.
10. Every evening the features are compared with the ones that the model learned from, and Evidently draws both.
    When they drift apart, an alert says whether it looks like a fault or like the market.

## Design principles

1. **Git decides which model is live.** Pipelines never deploy; they open a pull request. Rollback is `git revert`.
2. **One feature package** is shared by training, batch prediction and the API, which prevents training/serving skew.
3. **Every model is traceable** to a Git commit, an image digest and a DVC data version.
4. **Pipelines are idempotent.** Re-running a day gives the same result.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/). Downloading prices also needs an API key from a [DNSE](https://www.dnse.com.vn/)
account: set `DNSE_API_KEY` and `DNSE_API_SECRET`, or store them in `~/.config/stock-prediction/dnse.env`.

```sh
uv sync
uv run pre-commit install
uv run stock-prediction ingest                  # DNSE, the primary source
uv run stock-prediction ingest --source yahoo   # for cross-checking only
uv run stock-prediction compare
uv run stock-prediction validate                # writes data/validated/, or fails with a report
uv run stock-prediction features                # writes features and the target to data/features/
uv run stock-prediction evaluate                # walk-forward scores of LightGBM and the baselines, recorded in MLflow
uv run stock-prediction backtest                # what trading the predictions would have earned after costs
uv run dvc repro                                # the four steps above, skipping what has not changed
uv run stock-prediction tune                    # optional: searches hyperparameters with Optuna, writes params.yaml
uv run stock-prediction train                   # registers a new LightGBM version; needs a clean Git tree
uv run stock-prediction gate --version 1        # the checks a version must pass before it is used
uv run stock-prediction propose --version 1 --dry-run   # compares it with the champion, in plain words
uv run stock-prediction promote --version 1 --unserved  # makes it the champion, also used to roll back
uv run stock-prediction predict                 # 5-session forecasts by the champion
uv run stock-prediction save-news --to data/news   # optional: stores finance news from public RSS feeds
uv run explain-moves grade --by newest --only invented  # grades answers to "why did this stock move?"
uv run explain-moves grade --by model           # the same for a language model on an Ollama server, see moves/settings.yaml
uv run explain-moves why BSR                    # news that may explain the last move, from data/news and the prices
uv run explain-moves why BSR --trace            # the same, and keeps in MLflow what the model read and said
uv run explain-moves nightly --session 2027-03-10 --source s3://stock-prediction-daily  # explains every move of 2% or more, stores the answers in PostgreSQL and a trace of each in MLflow
uv run explain-moves check --main ../main       # what CI asks: is the committed score of this version, and not clearly below main's?
```

Runs and models go to the MLflow server of the cluster (see
[stock-prediction-gitops](https://github.com/Hoangvu75/stock-prediction-gitops)) when this is set, and can be browsed at
the same address:

```sh
export MLFLOW_TRACKING_URI=http://mlflow.localhost
```

Without it, they go to `mlflow.db` and `mlruns/` in this directory. To browse those, start MLflow and open
<http://localhost:5000>. The variable turns off
background workers that this project does not need, which saves about 2 GB of memory.

```sh
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1
```

Prices are never committed. Git only holds their hashes (`*.dvc` and `dvc.lock`); the data is in a private
Cloudflare R2 bucket. With access to it, `uv run dvc pull` restores the exact data of any commit. Without access, start
with `ingest`, which downloads the latest prices. Yahoo data is for personal use only.

## Tests

```sh
uv run pytest
```

The tests that copy sessions into PostgreSQL need a database. Without `PGHOST` they are skipped. Start one with:

```sh
docker run --rm -d --name test-postgres -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=test postgres:18.7-alpine@sha256:8b91ad9fee480dd9c050dd82285299bd6922db2a7cf19afb00fdb936ec561ce5
export PGHOST=127.0.0.1 PGPORT=55432 PGUSER=postgres PGPASSWORD=test PGDATABASE=postgres
```

## Container image

Every merge to `main` publishes `ghcr.io/hoangvu75/stock-prediction`, tagged with the commit; the cluster uses it by
digest. Before that, CI runs the whole pipeline on made-up prices inside the image and blocks vulnerabilities that have
a fix. To do the same here:

```sh
commit=$(git rev-parse HEAD)
docker build --build-arg GIT_COMMIT="$commit" --tag stock-prediction .
tests/image.sh stock-prediction "$commit"
```

## Repositories

| Repository | Contents |
|---|---|
| `stock-prediction` (this one) | Python code, tests, container images, CI |
| [`stock-prediction-gitops`](https://github.com/Hoangvu75/stock-prediction-gitops) | Desired state of the cluster, synced by Argo CD |
| [`stock-prediction-terraform`](https://github.com/Hoangvu75/stock-prediction-terraform) | Cloud resources outside the cluster: object storage in Cloudflare R2 |

The full roadmap, tool choices and their reasons are in [docs/PLAN.md](docs/PLAN.md) (Vietnamese).
