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
│   └── main.py             # Training and prediction workflows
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