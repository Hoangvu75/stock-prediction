# Stock Prediction MLOps

[![CI][ci-badge]][ci-workflow]

This system forecasts how the 30 stocks of Vietnam's VN30 index will move over the next 5 trading
sessions. The model is retrained every week, served over HTTP and watched every day; everything
runs on Kubernetes and is deployed by GitOps. The model is simple on purpose; the project is about
the system around it.

> **Does it make money? No.**
>
> On 2022-2025 it ranked the stocks slightly better than chance (rank_ic 0.042, where 0 is chance
> and 1 is perfect). On 2026, which was kept aside until the end, it showed no skill (-0.005). The
> system says so itself: it is on the model card of every version
> ([details](docs/notes/backtest.md), Vietnamese).
>
> This is a learning project, not investment advice. It ran on one computer (kind), not in a cloud. The
> cluster was taken down on 2026-12-30, when every phase was done; the pictures are from that week, and
> the GitOps repository builds it again.

## Architecture

![Architecture of the system on Kubernetes: serving, the daily and weekly pipelines, news and explanations, GitHub delivery, and platform services, with numbered steps 1 to 11](docs/architecture.svg)

1. Every trading day at 19:00, Argo Workflows downloads the prices. Pandera checks them and stops
   the run before anything is written if they are wrong. One shared package computes the features,
   the approved model predicts, and the last step checks the day.
2. Prices, features and predictions are kept in Cloudflare R2.
3. The newest features and predictions go to PostgreSQL, for the API.
4. Every Saturday the weekly pipeline downloads the prices again and freezes the exact dataset with
   DVC, so any model can be traced to its data.
5. It trains a new version and registers it in MLflow. Seven checks decide whether the version may
   go further.
6. It opens a pull request that changes one version number for staging and production. It never
   deploys by itself.
7. A person merges, and Argo CD applies it.
8. Staging loads the version from MLflow first. A smoke test asks it for all 30 stocks and compares
   each answer with the model file. Production follows only if all are equal.
9. Users call the API. It reads the features from PostgreSQL, asks the model on KServe, and records
   each answer.
10. Every hour, news headlines and summaries are collected from 18 RSS feeds.
11. At 21:05 on trading days, a language model on the local GPU explains the stocks that moved 2% or
    more by quoting one of the articles found for it, or says that no news explains it.

Images are built, scanned and signed by GitHub Actions. The cluster runs them by digest, and Kyverno
refuses unsigned ones.

## A tour

### A pull request decides which model is live

The pipeline wrote this pull request for version 9. It says in plain words that the scores differ
by less than noise, so the score does not say which one to run. A person decides, and merging is
the only way into production. Rollback is `git revert`.

![A GitHub comment from the model pipeline comparing version 8 and version 9: the same rank_ic and mae, a note that the scores differ by less than noise, and the top five stocks of each version](docs/images/model-pull-request.png)

### Is the model better? Nobody can tell

When a change touches features, parameters, data or libraries, CI trains the old and the new recipe
10 times each with the same seeds and comments the result. The seed alone moves the score between
0.038 and 0.048, so one training proves nothing.

![A GitHub Actions comment titled "Is the model better?", with a table of rank_ic for main and the pull request after 10 trainings, ending with "Nobody can tell"](docs/images/is-the-model-better.png)

### Every version says what it is not good for

Training writes this card into the registry: what the model learned from, how good it is, and what
nobody should use it for. The tags show that it passed the gate and staging.

![The MLflow registry page for version 9 of vn30-return-5d, with a description of what the model is for, a list of uses to avoid, and tags for the gate, staging and champion](docs/images/model-card.png)

### Pipelines run without anybody

Daily, weekly, news and explanation runs start on their own. Running a day again gives the same
result. Missed sessions are filled in with the model that was approved on that day.

![The Argo Workflows list of recent runs: daily, weekly, news and explanation workflows, each marked as succeeded](docs/images/pipeline-runs.png)

### A new model can take a share of the calls first

An exercise used version 3 as the canary. It got 10.1% of the calls. The two versions are compared
by errors, speed and the predictions themselves.

![A dashboard table and charts comparing version 5 as main with version 3 as canary: call counts, error rates, response times, and calls per second for each version](docs/images/canary.png)

### Every answer is checked again at night

The API can answer quickly and still be wrong, so the pipeline computes each recorded answer again.
Of 26,271 answers, 3 differed, and all three came from faults planted on purpose in exercises. The
lower table compares the features of the evening with the ones that the model learned from.

![A dashboard with 26,271 answers of the API, 3 different answers in red, a table of where the API and the pipeline disagree, and a table of how usual each feature was on 2026-12-29](docs/images/answers-checked.png)

### Drift raises an alert, not a training

The chart shows feature rsi_14 on 2026-12-29 (red) against the sessions the model learned from
(grey), drawn by Evidently. It looks different, yet there is no alert: the limit was measured on
usual evenings of the past. Drift does not start a training, because that was tried on past years
first: a model that was one year old did no worse ([details](docs/notes/weekly-pipeline.md)).

![An Evidently chart titled Drift in column rsi_14: red bars for the current distribution sit to the left of the grey bars for the reference, and the header says data drift was not detected](docs/images/drift.png)

### A language model that must quote its source

Why did a stock move? The model may only pick articles and quote them. Code checks every quote
against the article, and replaces a changed one by the headline. "No news explains it" is a valid
answer. What the model read and said is kept as a trace in MLflow. A pull request that changes the
prompt must bring its grades on 46 questions, and CI refuses it when they are clearly worse. Quotes
and headlines are blurred here because the articles belong to the news sites.

![A dashboard for session 2026-12-29 listing stocks that moved, with blurred quotes and headlines, some rows saying no news explains it, and a link to each trace](docs/images/moves.png)

### Git is the state of the cluster

Nobody applies manifests by hand. Argo CD keeps 19 applications, the whole platform and the model
itself, equal to what the [GitOps repository](https://github.com/Hoangvu75/stock-prediction-gitops) says.

![The Argo CD applications list, with the health filter showing 19 healthy applications and the sync filter showing 19 synced](docs/images/argocd.png)

## What was measured

| Question | Result | Details |
|---|---|---|
| What happens when a pod dies while the API gets 10 calls a second? | API or model pod: no call lost. Gateway: about 1 second of failed calls | [failures.md](docs/notes/failures.md) |
| What if the database is deleted under load? | 4,048 of 4,048 calls answered at 50 calls a second | [failures.md](docs/notes/failures.md) |
| Does a better score mean a better model? | Only by more than 0.005: the seed alone moves it that much | [is-it-better.md](docs/notes/is-it-better.md) |
| Does retraining more often help? | No: a one-year-old model was no worse | [weekly-pipeline.md](docs/notes/weekly-pipeline.md) |
| Does the prompt matter for the language model? | 23 of 36 questions right with a plain prompt, 34 with rules, same model | [llm-explanations.md](docs/notes/llm-explanations.md) |
| Would the predictions earn money after costs? | No: -15.2% a year on 2026, against -12.2% for holding all 30 stocks | [backtest.md](docs/notes/backtest.md) |
| How are incidents handled? | Two practice incidents, solved from the symptoms alone, each ended in a new safeguard | [incidents.md](docs/notes/incidents.md) |

The notes are in Vietnamese. They explain each idea from zero, with the numbers of this project.

## Design principles

1. **Git decides which model is live.** Pipelines never deploy; they open a pull request. Rollback is `git revert`.
2. **One feature package** is shared by training, batch prediction and the API, which prevents training/serving skew.
3. **Every model is traceable** to a Git commit, an image digest and a DVC data version.
4. **Pipelines are idempotent.** Re-running a day gives the same result.
5. **Tools must earn their place.** Feast was tried on the real features and left out: PostgreSQL
   and one step of the pipeline already do that job here ([feast.md](docs/notes/feast.md)).

## Built with

| Job | Tools |
|---|---|
| Data | Pandera, DVC, Cloudflare R2, PostgreSQL with CloudNativePG |
| Model | LightGBM, Optuna, MLflow |
| Pipelines | Argo Workflows |
| Serving | KServe, FastAPI, Cilium Gateway |
| Delivery | GitHub Actions, Argo CD, Terraform, Cosign, Kyverno |
| Operations | Prometheus, Alertmanager, Grafana, Evidently, Vault, cert-manager |
| Language model | Ollama, Gemma 4 12B, bge-m3 |

## Try it

Prices, features, walk-forward scores and a backtest, without a cluster and without the private data:

```sh
git clone https://github.com/Hoangvu75/stock-prediction.git
cd stock-prediction
uv sync
uv run stock-prediction ingest
uv run dvc repro
```

`ingest` needs the API key of a free [DNSE](https://www.dnse.com.vn/) account, in `DNSE_API_KEY` and
`DNSE_API_SECRET`. Everything else is in [docs/development.md](docs/development.md).
The cluster is built from the [GitOps repository](https://github.com/Hoangvu75/stock-prediction-gitops).

## Repositories

| Repository | Contents |
|---|---|
| `stock-prediction` (this one) | Python code, tests, container images, CI |
| [`stock-prediction-gitops`](https://github.com/Hoangvu75/stock-prediction-gitops) | Desired state of the cluster, synced by Argo CD |
| [`stock-prediction-terraform`](https://github.com/Hoangvu75/stock-prediction-terraform) | Cloud resources outside the cluster: object storage in Cloudflare R2 |

The roadmap, tool choices and reasons are in [docs/PLAN.md](docs/PLAN.md) (Vietnamese).

[ci-badge]: https://github.com/Hoangvu75/stock-prediction/actions/workflows/ci.yaml/badge.svg?branch=main
[ci-workflow]: https://github.com/Hoangvu75/stock-prediction/actions/workflows/ci.yaml
