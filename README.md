# MaatriSahayak ML

Maternal health risk prediction service built with FastAPI and scikit-learn. The project trains a `RandomForestClassifier` on tabular pregnancy health data, saves the trained model to `maatrisahyak.pkl`, and exposes an HTTP API for inference.

## What This Repository Contains

- `main.py`: FastAPI app that loads the pickled model and serves prediction endpoints.
- `retrain.py`: training script that rebuilds `maatrisahyak.pkl` from the CSV dataset.
- `test_model.py`: smoke test that loads the model and runs predictions on sample dataset rows.
- `train.py`: linearized notebook-style analysis and experimentation script.
- `content/Dataset - Updated.csv`: source dataset used for training and testing.
- `maatrisahyak.pkl`: trained model artifact currently checked into the repository.

## Project Flow

1. Read the maternal health dataset from `content/Dataset - Updated.csv`.
2. Impute selected numeric columns with a scaled `KNNImputer`.
3. Split rows into records with known and missing `Risk Level`.
4. Train a temporary Random Forest to infer missing `Risk Level` values.
5. Recombine the dataset, encode `Risk Level` as `Low -> 0` and `High -> 1`, then train the final Random Forest model.
6. Save the trained classifier to `maatrisahyak.pkl`.
7. Load that artifact in FastAPI and serve predictions through `/predict`.

## Dataset Summary

Observed from the current checked-in dataset:

- Rows: `1205`
- Columns: `12`
- Target column: `Risk Level`
- Class distribution: `713 Low`, `474 High`, `18 missing`

### Feature Columns

The model is trained on these 11 input features:

- `Age`
- `Systolic BP`
- `Diastolic`
- `BS`
- `Body Temp`
- `BMI`
- `Previous Complications`
- `Preexisting Diabetes`
- `Gestational Diabetes`
- `Mental Health`
- `Heart Rate`

### Missing Values Present In The CSV

- `Systolic BP`: `5`
- `Diastolic`: `4`
- `BS`: `2`
- `BMI`: `18`
- `Previous Complications`: `2`
- `Preexisting Diabetes`: `2`
- `Heart Rate`: `2`
- `Risk Level`: `18`

## API

### Start The Server

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

By default the API will be available at [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Endpoints

- `GET /`
  Returns a welcome message.
- `POST /predict`
  Accepts patient features and returns the numeric prediction plus a human-readable risk label.

### Request Body

Use these exact JSON keys:

```json
{
  "Age": 22,
  "Systolic_BP": 90,
  "Diastolic": 60,
  "BS": 9.0,
  "Body_Temp": 100,
  "BMI": 18.0,
  "Previous_Complications": 1,
  "Preexisting_Diabetes": 1,
  "Gestational_Diabetes": 0,
  "Mental_Health": 1,
  "Heart_Rate": 80
}
```

### Example Response

```json
{
  "prediction": 1,
  "risk_level": "High"
}
```

### Interactive Docs

FastAPI also exposes:

- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

## Training And Validation

### Retrain The Model

```bash
python retrain.py
```

Current observed output after retraining:

- Accuracy: `0.9876`
- Test split size: `241`

### Smoke Test The Saved Model

```bash
python test_model.py
```

This script:

- loads `maatrisahyak.pkl`
- confirms the expected feature order
- runs predictions on the first 5 dataset rows
- prints predictions and actual labels when available

## Installation

### Runtime Dependencies

The current `requirements.txt` contains the packages needed for the API and core ML flow:

- `fastapi`
- `uvicorn[standard]`
- `pydantic`
- `pandas`
- `numpy`
- `scikit-learn`

Install them with:

```bash
pip install -r requirements.txt
```

### Optional Analysis Dependencies

`notebook_script.py` also imports plotting and statistics libraries that are not listed in `requirements.txt`, including `matplotlib`, `seaborn`, and `scipy`. Install those separately if you want to run the exploratory analysis script.

## Repository Structure

```text
Maatrisahyak_ml/
|-- content/
|   `-- Dataset - Updated.csv
|-- main.py
|-- maatrisahyak.pkl
|-- README.md
|-- requirements.txt
|-- retrain.py
|-- test_model.py
|-- train.py
```

## Important Implementation Notes

- The API loads only the saved classifier, not a full preprocessing pipeline.
- Request payloads should be complete and numeric. The server does not perform notebook-style imputation at inference time.
- `main.py` maps model outputs as `0 -> Low` and `1 -> High`.
- The incoming API field names use underscores such as `Systolic_BP`, but they are converted internally to the training column names such as `Systolic BP`.
- The trained model artifact is committed to the repository, which makes the service runnable immediately but also means retraining will overwrite that file in place.

## Verified Against Current Codebase

The README has been aligned to the current repository contents and behavior observed from:

- `python retrain.py`
- `python test_model.py`
- a local FastAPI `POST /predict` request executed through `fastapi.testclient`
