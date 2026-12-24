# Breast Cancer Classification — End-to-End ML Application

> Educational project. Predictions are not medical advice.

## Project Overview

This project is one connected machine learning application, built in three assignments:

| Assignment | What was added |
|------------|----------------|
| 01 | Notebook exploration, clean Python modules, training and CLI prediction |
| 02 | FastAPI service with Pydantic input validation |
| 03 | Feature selection, Streamlit interface, Docker, and pytest |

- **Dataset:** Breast Cancer Wisconsin (from scikit-learn). 569 samples, 30 numeric features, 2 classes: malignant (212) and benign (357). No missing values.
- **Final model:** `StandardScaler` + `LogisticRegression`, trained on **10 features** selected with **RFE**.

## Architecture

```
TRAIN:  data → train/test split → RFE (training data only) → scaler + model → evaluate → save model + feature list
SERVE:  Streamlit → HTTP request → FastAPI + Pydantic → saved model → JSON response → Streamlit
RUN:    Docker image (model trained at build time) → container → /health and /predict on port 8000
```

## Feature Selection

### What I did

I tested all three feature-selection families on this dataset, compared their results, and then chose one method. I also tested different numbers of features to decide how many to keep.

All experiments used the same train/test split, and feature selection used the training data only.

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
- **Filter kept repeated information.** It selected `mean radius`, `mean perimeter`, and `mean area`. These three all measure the size of the cell, so they add almost no new information together. That is why Filter performed worst.
- **Embedded had high accuracy but missed more malignant cases.** For a medical problem, I preferred fewer missed malignant cases over a slightly higher accuracy.

### Step 2: Choosing how many features to keep (with RFE)

| Number of features | Accuracy | Malignant cases missed |
|--------------------|----------|------------------------|
| 30 (baseline) | 0.9825 | 1 |
| **10** | **0.9737** | **1** |
| 8 | 0.9737 | 1 |
| 6 | 0.9474 | 3 |
| 5 | 0.9474 | 3 |
| 4 | 0.9474 | 3 |
| 3 | 0.9386 | 2 |

**Why I kept 10 features and removed 20:**

- **Below 8 features, the model gets worse.** Missed malignant cases go up from 1 to 3.
- **8 and 10 features gave the same results.** I chose 10 instead of 8 to keep a small safety margin, because the test set is small (114 samples) and 8 is right at the point where performance starts to drop.
- **Removing the other 20 features costs very little.** Accuracy drops by less than 1% (one extra mistake, on a benign case), and the number of missed malignant cases stays the same.
- **The result is simpler.** Users enter 10 values instead of 30, in the API and in Streamlit.

The number of features can be changed with `N_FEATURES` in `.env`.

### Step 3: Why these 10 features

RFE trains the model, removes the weakest feature (the one with the smallest weight), and repeats until 10 features are left. The features that stay are the ones the model needs the most **when all features are used together**.

The selected features, in order:

`mean area`, `radius error`, `area error`, `worst radius`, `worst texture`, `worst perimeter`, `worst area`, `worst smoothness`, `worst concavity`, `worst concave points`

- **7 of the 10 are "worst" values** (the most extreme cells in each image). This makes sense, because malignant tumors are easiest to see in their most abnormal cells.
- **They cover different properties of the cell:** size (`area`, `radius`, `perimeter`), texture, smoothness, and shape (`concavity`, `concave points`).
- **The 20 removed features mostly repeat information** that the kept features already give. For example, `mean radius` and `mean perimeter` give almost the same information as `mean area` and `worst radius`.

### Final result: baseline vs selected model

| Metric | Baseline (30 features) | Selected (10 features) |
|--------|------------------------|------------------------|
| Accuracy | 0.9825 | 0.9737 |
| Precision | 0.9861 | 0.9859 |
| Recall | 0.9861 | 0.9722 |
| F1 score | 0.9861 | 0.9790 |

The selected model uses one third of the inputs, misses the same number of malignant cases (1), and makes only one extra mistake on a benign case.

### Preventing data leakage

The data is split first. RFE and the scaler are fitted on the training data only. The test set is used only for the final evaluation.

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
├── tests/                     # pytest tests
├── examples/                  # Example API request
├── models/                    # Saved model and feature list (created by training)
├── streamlit_app.py           # Streamlit interface
├── run.py                     # CLI entry point
├── Dockerfile                 # API image
├── .dockerignore              # Files excluded from the image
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
| `N_FEATURES` | Number of features to select | `10` |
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

### 4. Run Streamlit

Start the API first (locally or in Docker), then in another terminal:

```bash
uv run streamlit run streamlit_app.py
```

Open http://localhost:8501, load an example or enter the 10 values, and click **Predict**.

### 5. Run the API with Docker

The model is trained inside the image during the build, so a clean clone works without any extra step.

```bash
docker build -t breast-cancer-api .
docker run -d --name breast-cancer-api -p 8000:8000 breast-cancer-api
```

Check that it works:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/predict_request.json
```

Stop and remove the container:

```bash
docker stop breast-cancer-api
docker rm breast-cancer-api
```

Streamlit can call the container with the same `API_URL` (`http://127.0.0.1:8000`), because the container port is mapped to port 8000 on your computer.

### 6. Run the tests

```bash
uv run pytest -v
```

The tests train the model once, then check the saved model, the feature list, and the API responses.

## API

### `GET /health`

| Situation | Status | Response |
|-----------|--------|----------|
| Model loaded | 200 | `{"status": "ok", "model_loaded": true}` |
| Model not available | 503 | `{"status": "unavailable", "model_loaded": false}` |

### `POST /predict`

**Request:** a JSON object with exactly the 10 selected features. All values must be numbers greater than or equal to 0.

```json
{
  "mean area": 1001.0,
  "radius error": 1.095,
  "area error": 153.4,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst concavity": 0.7119,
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
| Missing feature | `"mean area"` not sent | 422 |
| Removed or unknown feature | `"mean radius"` sent | 422 |
| Wrong type | `"mean area": "abc"` | 422 |
| Negative value | `"mean area": -50` | 422 |
| Model not available | Model file missing | 503 |

Error details are written to the server log only. The client never sees stack traces or file paths.

## Code Quality

```bash
uv run ruff check .
uv run black .
uv run pre-commit run --all-files
uv run pytest
```

## Limitations

- The test set is small (114 samples), so one mistake changes accuracy by about 0.9%.
- This is an educational model. It is not clinically validated and must not be used for medical decisions.
- If the model is retrained while the API is running, restart the API to load the new model.