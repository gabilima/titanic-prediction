# Titanic Survival Prediction API

A small, complete example of taking a scikit-learn model to production: training with tracked metrics, a FastAPI service, Prometheus metrics with a Grafana dashboard, a Docker image that trains the model at build time, Kubernetes manifests and CI.

The model itself is deliberately simple (a random forest on the Kaggle Titanic data). The interesting part is the engineering around it.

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
{"survived": false, "survival_probability": 0.1233, "model_version": "20261212135405"}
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

Input fields use the Kaggle column names. `Age`, `Fare` and `Embarked` may be omitted and are imputed the same way as in training. Invalid values (for example `Pclass: 4` or an unknown field) return 422.

## Running without Docker

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
make install   # pip install -e ".[dev,tracking]"
make data      # downloads data/raw/train.csv
make train     # trains, evaluates and writes artifacts/; logs the run to ./mlruns
make serve     # http://localhost:8000/docs
make test
```

`make train` logs parameters, metrics and the model to MLflow (`mlflow ui` to browse them). Set `MLFLOW_TRACKING_URI` to use a remote tracking server instead of the local folder.

## Model

- Features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.
- Preprocessing: median imputation and scaling for numbers, most-frequent imputation and one-hot encoding for categories.
- Classifier: `RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)`.
- Evaluation: stratified 80/20 split (712 / 179 passengers) plus 5-fold cross-validation on the training part.

Results of `make train` on the 891-passenger training set:

| Metric (held-out 179 passengers) | Value |
|----------------------------------|-------|
| Accuracy                         | 0.805 |
| Precision                        | 0.804 |
| Recall                           | 0.652 |
| F1                               | 0.720 |
| ROC AUC                          | 0.841 |
| 5-fold CV accuracy (train split) | 0.812 ± 0.022 |

## Design choices

- **One artifact for preprocessing and model.** Both live in a single scikit-learn `Pipeline` saved with joblib, so the service cannot apply different preprocessing from training. A `model_metadata.json` next to it records version, parameters, metrics and the scikit-learn version.
- **The model is trained during `docker build`.** The image is self-contained and reproducible: the data download is checked against a SHA-256 hash and training uses fixed seeds. The final stage carries only the installed package and the artifact, runs as a non-root user and works with a read-only filesystem.
- **Inference handlers are plain `def`.** scikit-learn is CPU-bound, so FastAPI runs those handlers in its thread pool instead of blocking the event loop.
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

## Kubernetes

`k8s/` contains a namespace, ConfigMap, Deployment (2 replicas, rolling updates with no unavailable pods, readiness and liveness probes, resource limits, non-root and read-only root filesystem), Service, HorizontalPodAutoscaler (CPU based, 2 to 10 replicas) and PodDisruptionBudget.

`k8s/gateway/` exposes the API with the [Gateway API](https://gateway-api.sigs.k8s.io/) (Gateway + HTTPRoute) through [Envoy Gateway](https://gateway.envoyproxy.io/). It uses the Gateway API instead of an Ingress because the widely used ingress-nginx controller was [retired in March 2026](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/).

On every push and pull request, CI runs `scripts/k8s_smoke_test.sh`: it creates a [kind](https://kind.sigs.k8s.io/) cluster, installs Envoy Gateway, deploys the image, waits for the rollout and sends a prediction through the gateway. The same script runs locally if you have Docker, kind, kubectl and Helm:

```bash
docker build -t titanic-prediction:local .
scripts/k8s_smoke_test.sh
```

To deploy to your own cluster, push the image to a registry the cluster can pull from (CI publishes it to `ghcr.io/gabilima/titanic-prediction`), then:

```bash
kubectl apply -k k8s
kubectl -n titanic set image deployment/titanic-api api=ghcr.io/gabilima/titanic-prediction:latest
kubectl apply -k k8s/gateway   # needs a Gateway API implementation; edit controllerName if it isn't Envoy Gateway
```

The HPA needs metrics-server in the cluster, which kind does not install by default, so the autoscaling itself is not exercised in CI.

## CI/CD

GitHub Actions runs on every push and pull request:

1. `ruff` (lint and format) and `pytest`. Tests use a small synthetic dataset, so they run offline in a few seconds;
2. builds the Docker image, starts it and sends a real prediction;
3. validates the Kubernetes and Gateway API manifests against their schemas;
4. deploys to a kind cluster and predicts through the gateway (see above).

When all four pass on `main` or on a version tag (`v1.2.0`), the image is published to GitHub Container Registry as `latest`, as the version number and as the commit SHA:

```bash
docker run -p 8000:8000 ghcr.io/gabilima/titanic-prediction:latest
```

## Project layout

```
app/
  api/          routes and request/response schemas
  core/         settings and JSON logging
  ml/           features, model artifact, training script
  monitoring/   Prometheus metrics
  main.py       FastAPI app, request logging and metrics middleware
k8s/            Kubernetes manifests (kustomize)
monitoring/     Prometheus config, alert rules, Grafana dashboard
scripts/        data download
tests/          model and API tests
```

## Data

`scripts/download_data.py` fetches the 891-passenger training set with the Kaggle `train.csv` columns from a public GitHub mirror and checks its hash. You can also download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic/data) and save it to `data/raw/train.csv`.

## License

MIT
