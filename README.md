# Breast Cancer Classification

## Project Goal

The goal of this project is to turn a machine learning notebook into a clean and organized Python project. Each file has one clear responsibility, so the code is easy to read, change, and share.

## Dataset

Breast Cancer Wisconsin dataset from scikit-learn:

- 569 samples and 30 numeric features
- 2 classes: malignant (212) and benign (357)
- No missing values

## ML Pipeline

1. Load the data
2. Inspect the data (in the notebook)
3. Split into train (80%) and test (20%) with a stratified split
4. Scale the features with `StandardScaler`
5. Train a `LogisticRegression` model
6. Evaluate the model on the test set
7. Save the trained pipeline with `joblib`
8. Load the saved pipeline and predict without training again

The scaler and the model are in one scikit-learn `Pipeline`, trained on the training data only. This prevents data leakage.

## Model Choice

I used Logistic Regression because it is a simple model and works well for binary classification. `StandardScaler` is used because the features have very different scales.

## Project Structure

```
ml-production-project/
├── notebooks/01_exploration.ipynb   # Exploration and experiments
├── production_app/
│   ├── config.py           # Settings from .env
│   ├── logging_config.py   # Logging setup
│   ├── data.py             # Load and split data
│   ├── preprocessing.py    # Scaler
│   ├── training.py         # Build and train the pipeline
│   ├── evaluation.py       # Metrics
│   ├── model_service.py    # Save, load, and predict
│   ├── main.py             # Training and prediction workflows
│   ├── schemas.py          # Pydantic schemas (Assignment 02)
│   └── api.py              # FastAPI app (Assignment 02)
├── examples/               # Example API request (Assignment 02)
├── models/                 # Saved pipeline
├── run.py                  # Entry point
├── .env.example            # Example settings
└── pyproject.toml          # Dependencies and tool settings
```

## Evaluation Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1 score  | 0.9861 |

The model made 2 mistakes out of 114 test samples.

## Setup

Requirements: Git and uv.

```bash
git clone https://github.com/Rokiafaysal/ml-production-project.git
cd ml-production-project
uv sync                    # installs Python 3.12 and all dependencies
cp .env.example .env       # creates your settings file
uv run pre-commit install  # enables code quality checks before each commit
```

## Configuration

Settings are in the `.env` file: `APP_ENV`, `LOG_LEVEL`, `MODEL_PATH`, `TEST_SIZE`, `RANDOM_STATE`, `MAX_ITER`. See `.env.example` for example values.

## Usage

Train the model:

```bash
uv run python run.py train
```

Predict using the saved model:

```bash
uv run python run.py predict
```

## Code Quality

```bash
uv run ruff check .
uv run black .
uv run pre-commit run --all-files
```



---

# Assignment 02: ML API with FastAPI and Pydantic

## What Assignment 02 Adds

Assignment 02 continues the same project. The model is **not** trained again. The saved pipeline from Assignment 01 is now served through a REST API.

- `production_app/schemas.py` (new): Pydantic schemas for the request and the responses.
- `production_app/api.py` (new): FastAPI app with `GET /health` and `POST /predict`.
- `production_app/model_service.py` (extended): new `predict_one()` function that returns the class, label and probabilities for one observation.
- New dependencies: `fastapi` and `uvicorn`.

All Assignment 01 code still works as before.

## API Flow

```
HTTP request (JSON)
  → FastAPI endpoint (/predict)
  → Pydantic validation (PatientFeatures schema)
  → saved scikit-learn pipeline (loaded once from models/)
  → JSON response
```

If the input is invalid, Pydantic rejects it with **422** and the model is not called. The model is loaded once and reused for all requests. It is never trained inside a request.

## Running the API

1. Install dependencies and create `.env` (see **Setup** above).

2. Create the saved model (only needed once):

   ```bash
   uv run python run.py train
   ```

3. Start the API:

   ```bash
   uv run uvicorn production_app.api:app --reload
   ```

4. Open the interactive documentation: http://127.0.0.1:8000/docs

5. Stop the API with `Ctrl + C`.

## Endpoints

### `GET /health`

Checks if the service and the model are ready.

```bash
curl http://127.0.0.1:8000/health
```

| Situation          | Status | Response                                         |
|--------------------|--------|--------------------------------------------------|
| Model loaded       | 200    | `{"status": "ok", "model_loaded": true}`          |
| Model not available | 503   | `{"status": "unavailable", "model_loaded": false}` |

### `POST /predict`

Predicts the class of one observation.

**Request:** a JSON object with all 30 features, using the original dataset names (for example `"mean radius"`, `"radius error"`, `"worst radius"`). All values must be numbers greater than or equal to 0. Extra fields are not allowed. A full example is in `examples/predict_request.json`.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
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

## Validation Errors

Invalid requests return **422** with a list of errors. Each error shows the feature name (`loc`) and the problem (`msg`).

| Problem         | Example                    | Message                                      |
|-----------------|----------------------------|----------------------------------------------|
| Missing feature | `"mean radius"` not sent    | `Field required`                             |
| Wrong type      | `"mean texture": "abc"`     | `Input should be a valid number`             |
| Negative value  | `"mean area": -50`          | `Input should be greater than or equal to 0` |
| Unknown field   | `"age": 50`                 | `Extra inputs are not permitted`             |

If the model is not available, `/predict` returns **503** with `{"detail": "Model is not available."}`. Error details are written to the server log only, not sent to the client.

## Troubleshooting

| Problem                                  | Solution                                                         |
|------------------------------------------|------------------------------------------------------------------|
| `/health` returns 503                    | Train the model first: `uv run python run.py train`              |
| `/predict` returns 422                   | Check that all 30 feature names are spelled exactly as in the example |
| `address already in use`                 | Another app uses port 8000. Run with `--port 8001`               |
| `command not found: uvicorn`             | Start it through uv: `uv run uvicorn ...`                         |
| Model retrained while the API is running | Restart the API to load the new model                            |