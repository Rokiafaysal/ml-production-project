# Breast Cancer Classification — End-to-End ML Application

> Educational project. Predictions are not medical advice.

![Streamlit interface](docs/streamlit-malignant.png)

## Project Overview

This project is one connected machine learning application, built in three assignments:

| Assignment | What was added |
|------------|----------------|
| 01 | Notebook exploration, clean Python modules, training and CLI prediction |
| 02 | FastAPI service with Pydantic input validation |
| 03 | Feature selection, Streamlit interface, Docker, Docker Compose, and pytest |

- **Dataset:** Breast Cancer Wisconsin (from scikit-learn). 569 samples, 30 numeric features, 2 classes: malignant (212) and benign (357). No missing values.
- **Final model:** `StandardScaler` + `LogisticRegression`, trained on **8 features** selected with **RFE**.

## Tech Stack

Python 3.12 · scikit-learn · pandas · FastAPI · Pydantic · Streamlit · Docker · Docker Compose · Red Hat UBI · pytest · uv · Ruff · Black · pre-commit

## Architecture

```
TRAIN:  data → train/test split → RFE (training data only) → scaler + model → evaluate → save model + feature list
SERVE:  Streamlit (ui) → HTTP → FastAPI + Pydantic (api) → saved model → JSON response → Streamlit
RUN:    docker compose up → 2 containers on one network → ui calls api at http://api:8000
```

## Feature Selection

### What I did

I tested all three feature-selection families, compared them, and chose one method. Then I tested different numbers of features to decide how many to keep.

All experiments used the same train/test split. Feature selection used the training data only.

### The three families

| Family | How it works | Example | Strength | Limitation |
|--------|--------------|---------|----------|------------|
| Filter | Gives each feature a score with a statistic, without training the final model | `SelectKBest` (ANOVA F-test) | Very fast | Looks at each feature alone, so it can keep features that say the same thing |
| Wrapper | Trains a model on different feature sets and keeps the best one | `RFE` | Looks at features together | Slower, because the model is trained many times |
| Embedded | Selects features while the model is training | L1 regularization | Only one training run | Depends on the model type and the penalty strength |

### Step 1: Comparing the three methods (10 features each)

| Method | Accuracy | Malignant cases missed |
|--------|----------|------------------------|
| Baseline (all 30 features) | 0.9825 | 1 |
| Filter (`SelectKBest`) | 0.9474 | 2 |
| **Wrapper (`RFE`)** | **0.9737** | **1** |
| Embedded (L1) | 0.9825 | 2 |

**Why I chose RFE:**

- **Missing a malignant case is the most serious error.** RFE misses only 1 malignant case, the same as the baseline. Filter and Embedded both miss 2.
- **Filter kept repeated information.** It selected `mean radius`, `mean perimeter`, and `mean area`. These three all measure the size of the cell, so together they add almost no new information.
- **Embedded had high accuracy but missed more malignant cases.** For a medical problem, I preferred fewer missed malignant cases over slightly higher accuracy.

### Step 2: Choosing how many features to keep

The test set is small (114 samples), so one mistake changes accuracy by about 0.9%. To choose the number of features in a more reliable way, I used **cross-validation on the training data only**: 5 folds, repeated 5 times (25 runs). The test set was not used for this choice.

| Features | CV accuracy | CV malignant recall | Test accuracy | Test malignant missed |
|----------|-------------|---------------------|---------------|-----------------------|
| 30 (baseline) | 0.976 | 0.959 | 0.9825 | 1 |
| 12 | 0.967 | 0.946 | 0.9825 | 1 |
| 10 | 0.968 | 0.942 | 0.9737 | 1 |
| **8** | **0.966** | **0.942** | **0.9737** | **1** |
| 6 | 0.968 | 0.948 | 0.9474 | 3 |
| 5 | 0.967 | 0.949 | 0.9474 | 3 |
| 4 | 0.944 | 0.921 | 0.9474 | 3 |
| 3 | 0.948 | 0.931 | 0.9386 | 2 |

**Why I kept 8 features and removed 22:**

- **From 5 to 12 features, cross-validation gives almost the same result** (about 0.967). Below 5, performance clearly drops.
- **8 is the smallest number that stays stable in both checks.** With 5 or 6 features, cross-validation looks fine, but the test set misses 3 malignant cases instead of 1.
- **Removing 22 features costs very little.** Compared with the baseline, the model makes one extra mistake on a benign case, and misses the same number of malignant cases (1).
- **The result is simpler.** Users enter 8 values instead of 30, in the API and in Streamlit.

The number of features can be changed with `N_FEATURES` in `.env`.

### Step 3: Why these 8 features

RFE trains the model, removes the weakest feature (the one with the smallest weight), and repeats until 8 features are left. The features that stay are the ones the model needs the most **when all features are used together**.

The selected features:

`radius error`, `area error`, `worst radius`, `worst texture`, `worst perimeter`, `worst area`, `worst smoothness`, `worst concave points`

- **6 of the 8 are "worst" values** (the most extreme cells in each image). This makes sense, because malignant tumors are easiest to see in their most abnormal cells.
- **They cover different properties of the cell:** size (`radius`, `perimeter`, `area`), texture, smoothness, and shape (`concave points`), plus how much the cells differ from each other (`error` values).
- **The 22 removed features mostly repeat information** that the kept features already give. For example, `mean radius` and `mean area` give almost the same information as `worst radius` and `worst area`.

### Final result: baseline vs selected model

| Metric | Baseline (30 features) | Selected (8 features) |
|--------|------------------------|-----------------------|
| Accuracy | 0.9825 | 0.9737 |
| Precision | 0.9861 | 0.9859 |
| Recall | 0.9861 | 0.9722 |
| F1 score | 0.9861 | 0.9790 |

### Preventing data leakage

- The data is split first.
- RFE and the scaler are fitted on the training data only.
- The number of features was chosen with cross-validation on the training data only.
- The test set is used only for the final evaluation.
- A test (`test_scaler_is_fitted_on_training_data_only`) checks that the scaler did not see the test data.

## Project Structure

```
ml-production-project/
├── notebooks/01_exploration.ipynb   # Exploration and first experiments
├── production_app/
│   ├── config.py              # Settings from .env
│   ├── logging_config.py      # Logging setup
│   ├── data.py                # Load and split data
│   ├── preprocessing.py       # Scaler
│   ├── feature_selection.py   # RFE feature selection
│   ├── training.py            # Build and train the pipeline
│   ├── evaluation.py          # Metrics and baseline comparison
│   ├── model_service.py       # Save, load, and predict
│   ├── main.py                # Training and prediction workflows
│   ├── schemas.py             # Pydantic request and response schemas
│   └── api.py                 # FastAPI app
├── ui/
│   └── streamlit.py           # Streamlit interface
├── .streamlit/config.toml     # Streamlit theme
├── tests/                     # pytest tests
├── examples/                  # Example API request
├── models/                    # Saved model and feature list (created by training)
├── docs/                      # Screenshots
├── run.py                     # CLI entry point
├── Dockerfile.api             # API image
├── Dockerfile.streamlit       # Streamlit image
├── docker-compose.yaml               # Runs both containers together
├── requirements.txt           # Dependencies for Docker (exported from uv.lock)
├── .dockerignore              # Files excluded from the images
├── .env.example               # Example settings
└── pyproject.toml             # Dependencies and tool settings
```

## Setup

Requirements: Git, uv, and Docker Desktop (for the Docker part).

```bash
git clone https://github.com/Rokiafaysal/ml-production-project.git
cd ml-production-project
uv sync                    # installs Python 3.12 and all dependencies
cp .env.example .env       # creates your settings file
uv run pre-commit install  # enables code quality checks before each commit
```

## Configuration

All settings are read from `.env`. See `.env.example` for example values.

| Variable | Description | Default |
|----------|-------------|---------|
| `APP_ENV` | App environment | `development` |
| `LOG_LEVEL` | Log detail level | `INFO` |
| `MODEL_PATH` | Saved model file | `models/breast_cancer_pipeline.joblib` |
| `FEATURES_PATH` | Saved feature list | `models/selected_features.json` |
| `TEST_SIZE` | Part of the data used for testing | `0.2` |
| `RANDOM_STATE` | Random seed | `42` |
| `MAX_ITER` | Maximum training iterations | `1000` |
| `N_FEATURES` | Number of features to select | `8` |
| `API_URL` | API address used by Streamlit | `http://127.0.0.1:8000` |

## Usage

### 1. Train the model

```bash
uv run python run.py train
```

This trains the baseline and the selected model, logs the comparison, and saves two files in `models/`: the model and the selected feature list. The saved model is not in Git, so run this step after cloning.

### 2. CLI prediction

```bash
uv run python run.py predict
```

Loads the saved model and predicts 5 test samples, without training again.

### 3. Run the API locally

```bash
uv run uvicorn production_app.api:app --reload
```

Open http://127.0.0.1:8000/docs. Stop with `Ctrl + C`.

### 4. Run Streamlit locally

Start the API first, then in another terminal:

```bash
PYTHONPATH=. uv run streamlit run ui/streamlit.py
```

`PYTHONPATH=.` is needed because `ui/streamlit.py` imports the feature names from `production_app/schemas.py`. Without it, Python looks for `production_app` only inside `ui/` and cannot find it.

Open http://localhost:8501, load an example or enter the 8 values, and click **Predict**.

### 5. Run everything with Docker Compose (recommended)

```bash
docker compose up --build
```

Open http://localhost:8501. Stop with `Ctrl + C`, then remove the containers and the network:

```bash
docker compose down
```

To run in the background, use `docker compose up --build -d`, and check with `docker compose ps`.

### 6. Run the tests

```bash
uv run pytest -v
```

## Docker

### Two images, one Compose file

| Service | Dockerfile | Port | What it does |
|---------|------------|------|--------------|
| `api` | `Dockerfile.api` | 8000 | Trains the model at build time and serves `/health` and `/predict` |
| `ui` | `Dockerfile.streamlit` | 8501 | Streamlit interface that calls the API over HTTP |

### How the containers talk to each other

Docker Compose puts both containers on one network. Each container can reach the other by its **service name**. That is why `docker-compose.yaml` sets:

```yaml
environment:
  - API_URL=http://api:8000
```

Inside a container, `127.0.0.1` means the container itself, not your computer. So Streamlit must use `api` as the address, not `127.0.0.1`.

`.env` is passed to both containers with `env_file`. The `environment` value for `API_URL` overrides the one in `.env`.

### Base image: Red Hat UBI

Both images use `registry.access.redhat.com/ubi9/python-312`:

- **Free and public.** No Red Hat account or `docker login` is needed.
- **Runs as a non-root user (UID 1001) by default.** This is safer than running as root.
- **Working folder:** `/opt/app-root/src`. This folder belongs to user 1001, so training can write the model files there. Files are copied with `--chown=1001:0`.

### The model is trained at build time

`Dockerfile.api` runs `python run.py train` during the build, so a clean clone works without any extra step. Because of this:

- `.env` is not copied into the image (it is in `.dockerignore`), so training uses the default settings in `config.py`.
- Changing `N_FEATURES` in `.env` does **not** change the model inside the image. Change the default in `config.py` and run `docker compose up --build` again.

### Dependencies: `requirements.txt`

The images install dependencies with `pip` from `requirements.txt`. This file is exported from `uv.lock`, so the versions are the same as on your computer:

```bash
uv export --no-dev --no-hashes -o requirements.txt
```

Run this command again after adding a new package with `uv add`.

### Running one image only

```bash
docker build -f Dockerfile.api -t breast-cancer-api .
docker run -d --name breast-cancer-api -p 8000:8000 breast-cancer-api
curl http://127.0.0.1:8000/health
docker stop breast-cancer-api && docker rm breast-cancer-api
```

## Streamlit Interface

- **Two cards for the 8 inputs:** "Error values" (how much the cells differ) and "Worst values" (the most extreme cells).
- **Every field shows an example value and its usual range**, calculated from the training dataset.
- **Example buttons** fill in a real malignant or benign case.
- **Result card** with the predicted class, the model probability, and a bar for each class.
- **Unusual input warning:** if a value is outside the range seen in the dataset, the page shows a warning that the prediction may not be reliable. A model can give a very confident answer for inputs it has never seen, so this warning protects the user from trusting it.
- **Clear error messages** for missing values, invalid values (422), model not available (503), and API not reachable.

## API

### `GET /health`

| Situation | Status | Response |
|-----------|--------|----------|
| Model loaded | 200 | `{"status": "ok", "model_loaded": true}` |
| Model not available | 503 | `{"status": "unavailable", "model_loaded": false}` |

### `POST /predict`

**Request:** a JSON object with exactly the 8 selected features. All values must be numbers greater than or equal to 0.

```json
{
  "radius error": 1.095,
  "area error": 153.4,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst concave points": 0.2654
}
```

**Response (200):**

```json
{
  "predicted_class": 0,
  "label": "malignant",
  "probabilities": {"malignant": 1.0, "benign": 0.0}
}
```

`predicted_class` is `0` for malignant and `1` for benign.

### Errors

| Problem | Example | Status |
|---------|---------|--------|
| Missing feature | `"worst area"` not sent | 422 |
| Removed or unknown feature | `"mean area"` sent | 422 |
| Wrong type | `"worst area": "abc"` | 422 |
| Negative value | `"worst area": -50` | 422 |
| Model not available | Model file missing | 503 |

Error details are written to the server log only. The client never sees stack traces or file paths.

## Tests

24 tests. The model is trained once before the tests start (`tests/conftest.py`).

| File | Tests | What it checks |
|------|-------|----------------|
| `test_preprocessing.py` | 6 | Data shape, split sizes and class ratio, no shared rows, same split every time, scaler output, **scaler fitted on training data only** |
| `test_schemas.py` | 6 | Valid input, zero allowed, negative / missing / extra / wrong-type values rejected |
| `test_evaluation.py` | 4 | All four metrics returned, perfect scores, metrics match a hand calculation, comparison log line |
| `test_model.py` | 2 | Saved model uses the selected features, **API schema matches the saved features** |
| `test_api.py` | 6 | `/health`, valid `/predict`, missing / extra / invalid feature (422), model not available (503) |

## Code Quality

```bash
uv run ruff check .
uv run black .
uv run pre-commit run --all-files
uv run pytest
```

## Limitations

- The test set is small (114 samples), so one mistake changes accuracy by about 0.9%. Cross-validation was used to make the feature choice more reliable.
- This is an educational model. It is not clinically validated and must not be used for medical decisions.
- If the model is retrained while the API is running, restart the API to load the new model.