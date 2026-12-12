# Titanic Survival Prediction API

A small, complete example of taking a scikit-learn model to production: training with tracked metrics, a FastAPI service, Prometheus metrics with a Grafana dashboard, a Docker image that trains the model at build time, Kubernetes manifests and CI.

The model itself is deliberately simple (gradient boosting on the Kaggle Titanic data). The interesting part is the engineering around it.

## Quick start

You need Docker with the Compose plugin.

```bash
docker compose up --build
```

This builds the image (downloading the data and training the model inside the build), then starts:

| Service    | URL                          |
|------------|------------------------------|
| API docs   | http://localhost:8000/docs   |
| Prometheus | http://localhost:9090        |
| Grafana    | http://localhost:3000 (dashboard "Titanic Prediction API", no login needed to view) |

Ask for a prediction:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"}'
```

```json
{"survived": false, "survival_probability": 0.072, "model_version": "20261212161034"}
```

## Endpoints

| Method | Path                     | What it does |
|--------|--------------------------|--------------|
| POST   | `/api/v1/predict`        | Score one passenger |
| POST   | `/api/v1/predict/batch`  | Score up to 1,000 passengers in one call |
| GET    | `/api/v1/model`          | Version, parameters and test metrics of the loaded model |
| GET    | `/api/v1/drift`          | Input drift (PSI) per feature over the recent requests |
| GET    | `/health`                | Liveness: the process is up |
| GET    | `/ready`                 | Readiness: the model is loaded (503 otherwise) |
| GET    | `/metrics`               | Prometheus metrics |

Routes under `/api/v1` need an `X-API-Key` header when the server is started with `API_KEYS` (see [Authentication and rate limit](#authentication-and-rate-limit)). The probes and `/metrics` never do.

Input fields use the Kaggle column names. `Age`, `Fare` and `Embarked` may be omitted and are imputed the same way as in training. `Name` is optional too (see [Model](#model)). Invalid values (for example `Pclass: 4` or an unknown field) return 422.

## Running without Docker

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
make install   # pip install -e ".[dev,tracking]"
make data      # downloads data/raw/train.csv
make train     # trains, evaluates and writes artifacts/; logs the run to MLflow
make serve     # http://localhost:8000/docs
make test
```

`make train` logs parameters, metrics and the model to MLflow, by default in `./mlflow.db` and `./mlruns` (`mlflow ui` to browse them). Set `MLFLOW_TRACKING_URI` to use a tracking server instead.

## Model

- Inputs: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked` and, optionally, `Name`.
- Derived feature: the title in the name (Mr, Mrs, Miss, Master, or Rare for the 23 passengers with other titles, such as Dr or Countess). It carries age and marital status at once, and "Master" picks out boys, who survived far more often than men (58% against 16% in the training data). When `Name` is missing, the title is guessed from `Sex` and `Age`.
- Preprocessing: median imputation and scaling for numbers, most-frequent imputation and one-hot encoding for categories. Everything, title included, is one scikit-learn `Pipeline`.
- Classifier: `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)`.
- Evaluation: stratified 80/20 split (712 / 179 passengers) plus 5-fold cross-validation on the training part.

Results of `make train` on the 891-passenger training set:

| Metric (held-out 179 passengers) | Value |
|----------------------------------|-------|
| Accuracy                         | 0.816 |
| Precision                        | 0.810 |
| Recall                           | 0.681 |
| F1                               | 0.740 |
| ROC AUC                          | 0.845 |
| 5-fold CV accuracy (train split) | 0.823 ± 0.020 |

Without `Name`, the same held-out passengers get the same accuracy and a ROC AUC of 0.842, so callers that don't have the name lose very little.

### How the model was chosen

`scripts/compare_models.py` (`make compare`) scores four classifiers on three feature sets with 5-fold cross-validation repeated 5 times, on the training split only. The held-out passengers were used once, for the table above, after the choice.

| Classifier | Features | CV accuracy | CV ROC AUC |
|---|---|---:|---:|
| Logistic regression | inputs only | 0.803 ± 0.034 | 0.853 ± 0.032 |
| Logistic regression | + title | 0.823 ± 0.037 | 0.867 ± 0.030 |
| Logistic regression | + title + family size | 0.823 ± 0.037 | 0.867 ± 0.030 |
| Random forest (100 trees, depth 10) | inputs only | 0.817 ± 0.033 | 0.863 ± 0.034 |
| Random forest (100 trees, depth 10) | + title | 0.820 ± 0.030 | 0.869 ± 0.034 |
| Random forest (100 trees, depth 10) | + title + family size | 0.820 ± 0.031 | 0.868 ± 0.035 |
| **Gradient boosting (100 trees, depth 3)** | **+ title** | **0.828 ± 0.028** | **0.883 ± 0.031** |
| Gradient boosting (100 trees, depth 3) | inputs only | 0.826 ± 0.029 | 0.875 ± 0.031 |
| Gradient boosting (100 trees, depth 3) | + title + family size | 0.824 ± 0.031 | 0.887 ± 0.029 |
| Histogram gradient boosting | inputs only | 0.818 ± 0.036 | 0.868 ± 0.035 |
| Histogram gradient boosting | + title | 0.819 ± 0.034 | 0.871 ± 0.034 |
| Histogram gradient boosting | + title + family size | 0.819 ± 0.031 | 0.874 ± 0.033 |

The gaps are small next to the spread between folds (about ± 0.03), so read this as "gradient boosting with the title is at least as good as the rest", not as a clear winner. The title helps every model, most of all the linear one. Family size (`SibSp + Parch + 1`) adds nothing the model can't already get from `SibSp` and `Parch`, so it was left out. The previous model, the random forest on the inputs only, scored 0.805 accuracy and 0.841 ROC AUC on the held-out passengers.

## Retraining and model registry

A new model only replaces the current one if it does at least as well on the same held-out passengers. `app/ml/promote.py` scores both models (the "champion" in service and the newly trained "challenger") on the 20% split that training sets aside, and compares their ROC AUC. It is used in two places.

**In CI, on every pull request.** The `model-gate` job trains the model from the pull request's code and data and compares it with the model inside the published `latest` image. It fails if ROC AUC drops by more than 0.005, so a change that makes the model worse cannot be released by accident; the decision is shown in the job summary. New training data arrives the same way: a pull request that changes the pinned URL and hash in `scripts/download_data.py`. Once it is merged, CI publishes an image trained on the new data.

**Locally, with the MLflow Model Registry** (`pip install -e ".[tracking]"`):

```bash
python -m app.ml.train --register            # new version of "titanic-survival", alias "challenger"
python -m app.ml.promote --registry --export artifacts
```

`promote` moves the alias `champion` to the challenger only if it beats the champion by at least 0.001 ROC AUC, then writes the champion's files to `artifacts/`, which is what the API and the Docker image load. The API itself never talks to MLflow. Exit code 0 means promoted, 1 means the champion stays.

Limits worth knowing: the Kaggle data never changes, so retraining on it gives the same model and promotes nothing. Comparing on the held-out split of the new data favours the champion if it was trained on some of those passengers, which makes the gate stricter, not looser. And the champion in CI is loaded from a pickle made by older code, so a pull request that renames something the pickle refers to will break the gate and has to be compared by hand.

## Design choices

- **One artifact for preprocessing and model.** Both live in a single scikit-learn `Pipeline` saved with joblib, so the service cannot apply different preprocessing from training. A `model_metadata.json` next to it records version, parameters, metrics and the scikit-learn version.
- **The model is trained during `docker build`.** The image is self-contained and reproducible: the data download is checked against a SHA-256 hash and training uses fixed seeds. The final stage carries only the installed package and the artifact, runs as a non-root user and works with a read-only filesystem.
- **Inference runs in a worker thread, one at a time per process.** scikit-learn is CPU-bound, so it runs off the event loop; a limit of one thread (`INFERENCE_THREADS`) avoids the GIL contention that halved throughput in the load test.
- **One Uvicorn worker per container.** Scaling happens with replicas (see the HPA). It also keeps Prometheus counters correct, since each worker process would otherwise keep its own.
- **Liveness and readiness are separate.** The service starts even without a model, so `/health` still answers while `/ready` returns 503 and Kubernetes keeps traffic away.

## Monitoring

The API exports:

- `titanic_http_requests_total` and `titanic_http_request_duration_seconds`, labelled by route template (not raw path, to keep cardinality bounded);
- `titanic_predictions_total` by predicted outcome;
- `titanic_prediction_probability`, a histogram of predicted probabilities;
- `titanic_feature_psi`, input drift per feature (see below), and `titanic_drift_window_size`;
- `titanic_model_info`, with the served model version as a label.

### Input drift

Training stores a profile of each feature next to the model: decile bins for numbers, category shares for categories, with missing values as their own bin. The API keeps the last 500 passengers it scored and compares them with that profile using the Population Stability Index (PSI). The result is exported per feature to Prometheus and returned by `GET /api/v1/drift`. Nothing is computed until at least 100 passengers have arrived, and each replica measures the traffic it received.

A common rule of thumb reads PSI below 0.1 as stable and above 0.25 as a large shift, so the `TitanicInputDrift` alert fires above 0.25 for 15 minutes. Small windows are noisy: scoring the 179 held-out passengers, which come from the same data as training, gives a PSI of 0.10 for `Age` and below 0.06 for every other feature. Tripling every fare gives 3.6 for `Fare`.

Every request is logged as one JSON line with a request ID, which is also returned in the `X-Request-ID` header.

![Grafana dashboard](docs/grafana-dashboard.png)

*The provisioned dashboard after a few minutes of synthetic traffic: passengers resampled from the training data, then a shift to first-class women with no recorded age, plus some invalid requests (the 422s).*

`monitoring/` holds the Prometheus configuration, four alert rules (API down, 5xx rate above 5%, p95 latency of `/api/v1/predict` above 250 ms, input drift) and the provisioned Grafana dashboard.

## Authentication and rate limit

Set `API_KEYS` to a comma-separated list of keys and every route under `/api/v1` asks for one of them in the `X-API-Key` header; a missing or wrong key gets 401. Several keys let you hand one to each client and rotate them one at a time. With `API_KEYS` empty, the API is open and logs a warning at startup. That is the default for local runs, so the quick start works without a key.

```bash
API_KEYS=change-me docker compose up --build
curl -X POST http://localhost:8000/api/v1/predict \
  -H "X-API-Key: change-me" -H "Content-Type: application/json" \
  -d '{"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"}'
```

`RATE_LIMIT_PER_SECOND` and `RATE_LIMIT_BURST` turn on a token bucket per key: on average that many requests per second, with bursts up to the burst size. A request over the limit gets 429 with a `Retry-After` header, and shows up in the HTTP metrics with that status. A batch call counts as one request. The Kubernetes ConfigMap sets 20 per second with bursts of 40.

The counters live in each process's memory, so every replica counts on its own: with two replicas a key can get up to twice the limit. A limit shared across replicas needs a shared store, or a [global rate limit at the gateway](https://gateway.envoyproxy.io/docs/tasks/traffic/global-rate-limit/). The probes and `/metrics` are never limited.

## Load test

`loadtest/locustfile.py` has two [Locust](https://locust.io/) scenarios: one passenger per request, and 100 passengers per request. Each simulated user sends its next request as soon as the previous one returns, so the number of users is the number of requests in flight. `scripts/load_test.py` runs the scenarios one after another and prints the table below.

```bash
pip install -e ".[load]"
docker run -d --cpus=1 -p 8000:8000 ghcr.io/gabilima/titanic-prediction:latest
python scripts/load_test.py --duration 60s   # add API_KEY=... if the server needs a key
```

One container limited to one CPU, 60 seconds per row, with Locust running on the same 4-vCPU virtual machine (Intel Xeon, 2.30 GHz). Measured on 12 December 2026 with the current model; expect different numbers on other hardware.

| Scenario | Concurrent users | Requests/s | Passengers/s | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 passenger per request | 1 | 128 | 128 | 7 | 11 | 16 | 0 / 7707 |
| 1 passenger per request | 10 | 150 | 150 | 64 | 80 | 130 | 0 / 9022 |
| 1 passenger per request | 50 | 140 | 140 | 340 | 460 | 530 | 0 / 8427 |
| 100 passengers per request | 1 | 108 | 10,818 | 8 | 12 | 18 | 0 / 6492 |
| 100 passengers per request | 10 | 113 | 11,287 | 82 | 140 | 190 | 0 / 6774 |

What the numbers say:

- One process answers about 130 to 150 requests per second, and a request on its own takes about 7 ms.
- Scoring 100 passengers takes about as long as scoring one (8 ms against 7 ms at the median), because almost all of the time is a fixed cost per call. Timed outside the API, the whole pipeline takes 3.9 ms for one passenger and 4.0 ms for 100. Most of that is the preprocessing step (3.4 ms); the classifier itself takes 0.16 ms. HTTP and validation add the rest. A client with many passengers should use the batch endpoint: about 11,000 passengers per second instead of about 150.
- Past about 10 requests in flight, extra requests only wait in line: the median goes from 64 ms with 10 users to 340 ms with 50.
- More CPUs help only with more processes. Two Uvicorn workers on two CPUs served 267 requests per second with 10 users and 256 with 50 (p95 of 65 ms and 270 ms). In Kubernetes that means more replicas, which is what the HPA adds.

### What the first run found

The first version of the API ran inference in FastAPI's default thread pool, which allows up to 40 threads. Inference holds Python's GIL most of the time, so parallel requests fought over it, and throughput fell when load went up. Pinning the container to a single core (`--cpuset-cpus=0`) made the drop disappear. Limiting inference to one thread per process fixed it. Same setup as above, with the random forest the API used at the time:

| Scenario | Concurrent users | Requests/s before | Requests/s after | p95 before (ms) | p95 after (ms) |
|---|---:|---:|---:|---:|---:|
| 1 passenger per request | 1 | 80 | 87 | 19 | 18 |
| 1 passenger per request | 10 | 55 | 92 | 240 | 130 |
| 1 passenger per request | 50 | 55 | 76 | 1200 | 820 |
| 100 passengers per request | 10 | 49 | 75 | 280 | 190 |

The switch to gradient boosting (see [Model](#model)) then raised throughput to the numbers in the first table: its 100 shallow trees score a passenger in 0.16 ms, against about 3.5 ms for the forest's 100 deeper ones.

## Kubernetes

`k8s/` contains a namespace, ConfigMap, Deployment (2 replicas, rolling updates with no unavailable pods, readiness and liveness probes, resource limits, non-root and read-only root filesystem), Service, HorizontalPodAutoscaler (CPU based, 2 to 10 replicas) and PodDisruptionBudget.

`k8s/gateway/` exposes the API with the [Gateway API](https://gateway-api.sigs.k8s.io/) (Gateway + HTTPRoute) through [Envoy Gateway](https://gateway.envoyproxy.io/). It uses the Gateway API instead of an Ingress because the widely used ingress-nginx controller was [retired in March 2026](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/).

On every push and pull request, CI runs `scripts/k8s_smoke_test.sh`: it creates a [kind](https://kind.sigs.k8s.io/) cluster, installs Envoy Gateway, deploys the image with a random API key, waits for the rollout, checks that a request without the key gets 401 and sends a prediction with it through the gateway. The same script runs locally if you have Docker, kind, kubectl and Helm:

```bash
docker build -t titanic-prediction:local .
scripts/k8s_smoke_test.sh
```

To deploy to your own cluster, push the image to a registry the cluster can pull from (CI publishes it to `ghcr.io/gabilima/titanic-prediction`), then:

```bash
kubectl apply -k k8s
kubectl -n titanic create secret generic titanic-api-keys --from-literal=API_KEYS=<your key>
kubectl -n titanic set image deployment/titanic-api api=ghcr.io/gabilima/titanic-prediction:latest
kubectl apply -k k8s/gateway   # needs a Gateway API implementation; edit controllerName if it isn't Envoy Gateway
```

The HPA needs metrics-server in the cluster, which kind does not install by default, so the autoscaling itself is not exercised in CI.

## Deploying to Google Cloud Run

`infra/gcp/` is Terraform for running the published image on [Cloud Run](https://cloud.google.com/run): the service (scales to zero, at most `max_instances` instances), a service account for it, the API keys in Secret Manager, public access (the API key protects `/api/v1`), and the pieces that let GitHub Actions deploy without a key file (Workload Identity Federation limited to this repository's `main` branch).

You need a Google Cloud project with billing turned on, plus Terraform and the gcloud CLI.

```bash
gcloud auth application-default login
cd infra/gcp
cp terraform.tfvars.example terraform.tfvars   # set project_id and api_keys
terraform init
terraform apply
curl -H "X-API-Key: <your key>" "$(terraform output -raw url)/api/v1/model"
```

To deploy every merge to `main`, save the values of `terraform output github_variables` as repository variables (Settings > Secrets and variables > Actions > Variables). From then on CI's `deploy` job sends each newly published image to Cloud Run and checks that `/ready` answers; until the variables exist, the job is skipped.

Cost: Cloud Run's free tier covers, every month, 2 million requests, 180,000 vCPU-seconds and 360,000 GiB-seconds ([pricing page](https://cloud.google.com/run/pricing), checked in December 2026; prices change). With CPU billed only while a request is being handled and no instances kept warm, a demo stays well inside it. Setting a budget alert in the Google Cloud console is still a good idea.

Things that work differently there:

- Prometheus metrics, drift windows and rate-limit counters live in each instance's memory, so they reset whenever Cloud Run scales to zero. Cloud Run's own request metrics are in Cloud Monitoring.
- `/metrics` is reachable by anyone who has the URL.
- The first request after a quiet period waits for an instance to start.
- The API keys are also written to the Terraform state, which stays on your machine (it is git-ignored).

## CI/CD

GitHub Actions runs on every push and pull request:

1. `ruff` (lint and format) and `pytest`. Tests use a small synthetic dataset, so they run offline in a few seconds;
2. builds the Docker image, starts it and sends a real prediction;
3. validates the Kubernetes and Gateway API manifests against their schemas;
4. deploys to a kind cluster and predicts through the gateway with an API key (see above);
5. trains the model and checks it is not worse than the published one (see [Retraining and model registry](#retraining-and-model-registry));
6. checks that the Terraform in `infra/gcp` is formatted and valid.

When all six pass on `main` or on a version tag (`v1.2.0`), the image is published to GitHub Container Registry as `latest`, as the version number and as the commit SHA. On `main`, it is then deployed to Cloud Run if that has been set up (see above).

```bash
docker run -p 8000:8000 ghcr.io/gabilima/titanic-prediction:latest
```

## Project layout

```
app/
  api/          routes and request/response schemas
  core/         settings and JSON logging
  ml/           features, model artifact, training, promotion gate, MLflow registry
  monitoring/   Prometheus metrics
  main.py       FastAPI app, request logging and metrics middleware
infra/gcp/      Terraform for Google Cloud Run
k8s/            Kubernetes manifests (kustomize)
loadtest/       Locust scenarios
monitoring/     Prometheus config, alert rules, Grafana dashboard
scripts/        data download, kind smoke test, load test runner
tests/          model and API tests
```

## Data

`scripts/download_data.py` fetches the 891-passenger training set with the Kaggle `train.csv` columns from a public GitHub mirror and checks its hash. You can also download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic/data) and save it to `data/raw/train.csv`.

## License

MIT
