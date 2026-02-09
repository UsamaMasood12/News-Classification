# 📰 News Classification MLOps Pipeline

A production-ready, end-to-end MLOps pipeline for classifying news articles into categories (Business, Entertainment, Politics, Sport, Tech). Built with FastAPI, scikit-learn, Docker, Kubernetes, and modern observability tools.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-blue.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Detailed File Documentation](#-detailed-file-documentation)
- [API Reference](#-api-reference)
- [Configuration](#-configuration)
- [Testing](#-testing)
- [Deployment](#-deployment)
- [Monitoring](#-monitoring)
- [Contributing](#-contributing)

---

## 🎯 Overview

This project implements a complete MLOps workflow for text classification:

| Feature | Description |
|---------|-------------|
| **🔄 Automated Pipeline** | Data download, preprocessing, training, and evaluation orchestrated with Prefect |
| **⚡ Production API** | FastAPI with authentication, rate limiting, caching, and batch predictions |
| **📊 Experiment Tracking** | MLflow for model versioning, metrics logging, and model registry |
| **📈 Observability** | Prometheus metrics + Grafana dashboards for monitoring |
| **🐳 Containerization** | Docker Compose for local dev, Kubernetes manifests for production |
| **🧪 Testing** | Unit tests + load testing with Locust |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              User / Client                                   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FastAPI REST API (:7860)                             │
│         • Authentication (API Key)  • Rate Limiting  • Caching              │
│         • Single/Batch Predictions  • Prometheus Metrics                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              ▼                       ▼                       ▼
┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────┐
│   MLflow (:5000)    │  │  Prefect (:4200)    │  │ Prometheus (:9090)  │
│  • Model Registry   │  │  • Orchestration    │  │  • Metrics Store    │
│  • Experiment Track │  │  • Pipeline Runs    │  │  • Alerting         │
└─────────────────────┘  └─────────────────────┘  └─────────────────────┘
                                                            │
                                                            ▼
                                                  ┌─────────────────────┐
                                                  │  Grafana (:3000)    │
                                                  │  • Dashboards       │
                                                  │  • Visualization    │
                                                  └─────────────────────┘
```

---

## 📁 Project Structure

```
A-to-Z-MLOps/
│
├── 📂 src/                          # Source code
│   ├── 📂 api/                      # FastAPI application
│   │   ├── main.py                  # API endpoints and server
│   │   └── templates/               # HTML templates for UI
│   │
│   ├── 📂 data/                     # Data processing
│   │   ├── download.py              # Kaggle dataset download
│   │   └── preprocess.py            # Data cleaning and splitting
│   │
│   ├── 📂 models/                   # ML model code
│   │   ├── train.py                 # Model training with MLflow
│   │   └── evaluate.py              # Model evaluation and reports
│   │
│   └── 📂 pipelines/                # Orchestration
│       └── pipeline.py              # Prefect workflow definition
│
├── 📂 configs/                      # Configuration files
│   ├── mlflow_config.yaml           # MLflow settings
│   ├── model_params.yaml            # Hyperparameter grids
│   ├── prefect_config.yaml          # Prefect settings
│   ├── prometheus.yml               # Prometheus scrape config
│   └── 📂 grafana/                  # Grafana provisioning
│       ├── dashboard.json           # Pre-built dashboard
│       ├── datasource.yml           # Prometheus datasource
│       └── dashboard-provider.yml   # Dashboard provider config
│
├── 📂 data/                         # Data directory
│   └── raw/                         # Raw downloaded data
│
├── 📂 tests/                        # Test suite
│   ├── test_model.py                # API and model tests
│   └── stress_test.py               # Locust load testing
│
├── 📂 k8s/                          # Kubernetes manifests
│   ├── 00-namespace.yml             # Namespace definition
│   ├── 02-configmap.yml             # Configuration
│   ├── 03-prometheus-deployment.yml # Prometheus
│   ├── 04-grafana-deployment.yml    # Grafana
│   ├── 05-mlflow-deployment.yml     # MLflow
│   ├── 06-prefect-deployment.yml    # Prefect
│   ├── 07-api-deployment.yml        # API deployment
│   ├── 08-locust-deployment.yml     # Load testing
│   └── DEPLOYMENT-GUIDE.md          # K8s deployment guide
│
├── 📂 notebooks/                    # Jupyter notebooks
│   └── exploration.ipynb            # Data exploration
│
├── 📂 wiki/                         # Documentation
│   ├── Home.md                      # Wiki home
│   ├── Quick-Start.md               # Setup guide
│   ├── API-Reference.md             # API documentation
│   ├── Configuration.md             # Config guide
│   ├── Project-Structure.md         # Structure details
│   ├── Monitoring.md                # Observability guide
│   ├── Cloud-Deployment.md          # Cloud deployment
│   ├── Development.md               # Development guide
│   ├── Testing.md                   # Testing guide
│   └── Troubleshooting.md           # Common issues
│
├── 📂 .github/workflows/            # CI/CD
│   ├── main.yml                     # Docker image publishing
│   └── sync-wiki.yml                # Wiki synchronization
│
├── Dockerfile                       # Container definition
├── docker-compose.yml               # Multi-service orchestration
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment template
├── .gitignore                       # Git ignore rules
├── .dockerignore                    # Docker ignore rules
└── LICENSE                          # MIT License
```

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+ (for local development)
- Kaggle API credentials (for data download)

### 1. Clone and Configure

```bash
git clone https://github.com/UsamaMasood12/News-Classification.git
cd News-Classification

# Copy environment template and configure
cp .env.example .env
```

### 2. Edit `.env` File

```env
# Required
API_KEY=your_secure_api_key
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_API_KEY=your_kaggle_key

# Optional - set RUN_PIPELINE=true to auto-train on startup
RUN_PIPELINE=true
```

### 3. Start Services

```bash
docker-compose up -d
```

### 4. Access Services

| Service | URL | Description |
|---------|-----|-------------|
| 🔥 **API & Docs** | http://localhost:7860/docs | Swagger UI |
| 📈 **MLflow** | http://localhost:5000 | Experiment tracking |
| 📊 **Grafana** | http://localhost:3000 | Dashboards (admin/admin) |
| 🔍 **Prometheus** | http://localhost:9090 | Metrics |
| ⚙️ **Prefect** | http://localhost:4200 | Orchestration UI |
| 🔨 **Locust** | http://localhost:8089 | Load testing |

### 5. Test the API

```bash
# Single prediction
curl -X POST "http://localhost:7860/predict" \
  -H "X-API-Key: your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"title": "Apple releases new iPhone with AI features"}'

# Batch prediction
curl -X POST "http://localhost:7860/predict/batch" \
  -H "X-API-Key: your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"titles": ["Stock market hits record high", "New movie breaks box office records"]}'
```

---

## 📄 Detailed File Documentation

### Source Code (`src/`)

#### `src/api/main.py`
The main FastAPI application providing REST endpoints for news classification.

**Key Features:**
- **Authentication**: API key validation via `X-API-Key` header
- **Rate Limiting**: Configurable limits per endpoint (10000/min default, 3000/min predict)
- **Caching**: TTL-based prediction caching to reduce model inference
- **Prometheus Metrics**: Request counts, latencies, cache hits/misses, prediction distributions
- **Model Loading**: Auto-loads from MLflow registry or falls back to local `.joblib`

**Endpoints:**
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Landing page |
| `/info` | GET | Model status and metadata |
| `/predict` | POST | Single prediction (requires API key) |
| `/predict/batch` | POST | Batch predictions up to 100 titles |
| `/metrics` | GET | Prometheus metrics |

---

#### `src/data/download.py`
Downloads the BBC News dataset from Kaggle.

**Functionality:**
- Authenticates with Kaggle API
- Downloads dataset to `data/raw/`
- Cleans up archive files, keeping only `bbc-news-data.csv`

**Usage:**
```bash
python -m src.data.download
```

---

#### `src/data/preprocess.py`
Preprocesses raw data for training.

**Functionality:**
- Loads raw CSV (tab-separated)
- Drops missing values
- Splits into train/val/test (80/10/10)
- Saves to `data/processed/`

**Output Files:**
- `train.csv` - Training set
- `val.csv` - Validation set
- `test.csv` - Test set

---

#### `src/models/train.py`
Trains classification models with MLflow tracking.

**Supported Classifiers:**
- `logistic` - Logistic Regression (default)
- `svm` - Linear SVM
- `rf` - Random Forest

**Features:**
- TF-IDF vectorization (10k max features)
- GridSearchCV hyperparameter tuning
- MLflow experiment tracking and model registry
- Metrics: accuracy, F1, precision, recall, ROC-AUC, log loss

**Usage:**
```bash
python -m src.models.train
```

---

#### `src/models/evaluate.py`
Evaluates trained models and generates reports.

**Outputs:**
- Confusion matrix visualization (`models/confusion_matrix.png`)
- ROC curves (`models/roc_auc_curves.png`)
- Markdown report (`models/model_evaluation_report.md`)

---

#### `src/pipelines/pipeline.py`
Prefect orchestration flow for end-to-end ML pipeline.

**Pipeline Tasks:**
1. `download_data()` - Fetch dataset from Kaggle
2. `preprocess_data()` - Clean and split data
3. `train()` - Train model with hyperparameter tuning
4. `evaluate_model()` - Generate evaluation metrics
5. `run_pytest()` - Execute test suite
6. `api_smoke_test()` - Continuous API health check

**Usage:**
```bash
python -m src.pipelines.pipeline
```

---

### Configuration (`configs/`)

#### `mlflow_config.yaml`
```yaml
tracking_uri: ${MLFLOW_TRACKING_URI:http://mlflow:5000}
experiment_name: news-classification
```

#### `model_params.yaml`
Hyperparameter grids for GridSearchCV:
```yaml
logistic:
  tfidf__max_features: [5000, 10000]
  tfidf__ngram_range: [[1, 1], [1, 2]]
  classifier__C: [0.1, 1.0, 10.0]
```

#### `prometheus.yml`
Prometheus scrape configuration targeting the API at port 7860.

---

### Tests (`tests/`)

#### `test_model.py`
Comprehensive pytest test suite:

| Test | Description |
|------|-------------|
| `test_fastapi_health` | Predict endpoint with valid API key |
| `test_predict_missing_field` | Validation for missing fields |
| `test_info_endpoint` | Model info endpoint |
| `test_predict_no_api_key` | Auth check for missing key |
| `test_predict_invalid_api_key` | Auth check for invalid key |
| `test_batch_predict` | Batch prediction functionality |
| `test_batch_predict_empty_list` | Validation for empty batch |
| `test_rate_limit_*` | Rate limiting behavior |

**Run Tests:**
```bash
pytest tests/test_model.py -v
```

#### `stress_test.py`
Locust load testing configuration for API stress testing.

**Run Load Test:**
```bash
locust -f tests/stress_test.py --host=http://localhost:7860
```

---

### Docker Files

#### `Dockerfile`
Multi-stage secure container build:
- Base: `python:3.10-slim`
- Non-root user (`appuser`) for security
- Entrypoint script for Kaggle credentials and service health checks
- Health check on `/info` endpoint

#### `docker-compose.yml`
Orchestrates 6 services:

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `api` | Custom build | 7860 | FastAPI application |
| `mlflow` | `ghcr.io/mlflow/mlflow` | 5000 | Experiment tracking |
| `prefect` | `prefecthq/prefect:3-latest` | 4200 | Orchestration |
| `prometheus` | `prom/prometheus` | 9090 | Metrics collection |
| `grafana` | `grafana/grafana` | 3000 | Visualization |
| `locust` | `locustio/locust` | 8089 | Load testing |

---

### Kubernetes (`k8s/`)

Complete K8s manifests for production deployment:

| File | Purpose |
|------|---------|
| `00-namespace.yml` | Creates `mlops` namespace |
| `02-configmap.yml` | Environment configuration |
| `03-prometheus-deployment.yml` | Prometheus StatefulSet |
| `04-grafana-deployment.yml` | Grafana Deployment |
| `05-mlflow-deployment.yml` | MLflow Deployment |
| `06-prefect-deployment.yml` | Prefect Deployment |
| `07-api-deployment.yml` | API Deployment with HPA |
| `08-locust-deployment.yml` | Locust Deployment |

**Deploy to Kubernetes:**
```bash
kubectl apply -f k8s/
```

---

### CI/CD (`.github/workflows/`)

#### `main.yml`
Automated Docker image publishing on push to `main`:
- Builds Docker image
- Pushes to Docker Hub and GitHub Container Registry
- Generates attestation for supply chain security

---

## 📡 API Reference

### Authentication
All prediction endpoints require the `X-API-Key` header:
```bash
-H "X-API-Key: your_api_key"
```

### Endpoints

#### GET `/info`
Returns model status and metadata.

**Response:**
```json
{
  "model_loaded": true,
  "model_name": "news_classifier_logistic",
  "model_version": "latest",
  "classes": ["business", "entertainment", "politics", "sport", "tech"]
}
```

#### POST `/predict`
Single news title classification.

**Request:**
```json
{
  "title": "Apple announces new MacBook with M3 chip"
}
```

**Response:**
```json
{
  "category": "tech",
  "confidence": 0.92
}
```

#### POST `/predict/batch`
Batch prediction for up to 100 titles.

**Request:**
```json
{
  "titles": [
    "Stock market reaches all-time high",
    "New blockbuster movie breaks records"
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {"title": "Stock market reaches all-time high", "category": "business", "confidence": 0.88},
    {"title": "New blockbuster movie breaks records", "category": "entertainment", "confidence": 0.95}
  ],
  "total": 2,
  "successful": 2,
  "failed": 0
}
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | - | Required API key for authentication |
| `MODEL_NAME` | `news_classifier_logistic` | Model name in registry |
| `MODEL_VERSION` | `1` | Model version to load |
| `CACHE_TTL` | `3600` | Prediction cache TTL (seconds) |
| `KAGGLE_USERNAME` | - | Kaggle API username |
| `KAGGLE_API_KEY` | - | Kaggle API key |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server URL |
| `RUN_PIPELINE` | `false` | Run pipeline on startup |
| `RATE_LIMIT_DEFAULT` | `10000/minute` | Default rate limit |
| `RATE_LIMIT_PREDICT` | `3000/minute` | Predict endpoint limit |
| `RATE_LIMIT_BATCH` | `1000/minute` | Batch endpoint limit |

---

## 🧪 Testing

### Unit Tests
```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/test_model.py -v
```

### Load Testing
```bash
# Via Docker Compose (already running)
# Access Locust UI at http://localhost:8089

# Or run locally
locust -f tests/stress_test.py --host=http://localhost:7860
```

---

## 📈 Monitoring

### Prometheus Metrics

Available at `/metrics`:
- `http_requests_total` - Request count by method, endpoint, status
- `http_request_duration_seconds` - Request latency histogram
- `news_predictions_total` - Predictions by category
- `news_prediction_confidence` - Confidence score distribution
- `prediction_cache_hits_total` - Cache hit count
- `prediction_cache_misses_total` - Cache miss count
- `rate_limit_exceeded_total` - Rate limit violations

### Grafana Dashboards

Pre-configured dashboards available at http://localhost:3000 (admin/admin):
- Request rates and latencies
- Prediction distributions
- Cache performance
- Rate limiting metrics

---

## 🚢 Deployment

### Local Development
```bash
docker-compose up -d
```

### Kubernetes Production
```bash
# Apply all manifests
kubectl apply -f k8s/

# Check deployment status
kubectl -n mlops get pods
```

See `k8s/DEPLOYMENT-GUIDE.md` for detailed cloud deployment instructions (AWS, GKE, AKS).

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/new-feature`
3. Make changes and test
4. Commit: `git commit -m 'Add new feature'`
5. Push: `git push origin feature/new-feature`
6. Open a Pull Request

---

## 📜 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 📞 Contact

- **Author**: Usama Masood
- **Email**: umasood.bee17seecs@seecs.edu.pk
- **GitHub**: [@UsamaMasood12](https://github.com/UsamaMasood12)

---

<p align="center">
  <b>⭐ Star this repository if you find it helpful!</b>
</p>
