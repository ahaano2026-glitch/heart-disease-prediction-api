# Heart Disease Prediction API

An educational machine-learning REST API that predicts the presence of
heart disease from 13 clinical input features using a Logistic
Regression model. The model is served through **FastAPI**, packaged with
**Docker**, stored in **GitHub**, and deployed on **Render**.

> **Disclaimer:** This project is for educational and demonstration
> purposes only. It is not a medical device and must not be used to
> diagnose, treat, or make clinical decisions.

## Live Demo

-   **API base URL:**
    https://heart-disease-prediction-api-55s4.onrender.com
-   **Swagger UI:**
    https://heart-disease-prediction-api-55s4.onrender.com/docs
-   **Health check:**
    https://heart-disease-prediction-api-55s4.onrender.com/health
-   **Model information:**
    https://heart-disease-prediction-api-55s4.onrender.com/info

## Project Overview

This project demonstrates an end-to-end machine-learning deployment
workflow:

1.  Explore and prepare the heart disease dataset.
2.  Train a Logistic Regression classifier.
3.  Save the trained preprocessing and prediction pipeline with Joblib.
4.  Build a REST API using FastAPI and Pydantic validation.
5.  Package the application and model in a Docker image.
6.  Push the source code to GitHub.
7.  Deploy the containerised API to Render.

## Technology Stack

-   Python
-   Pandas and NumPy
-   Scikit-learn
-   Joblib
-   FastAPI and Pydantic
-   Uvicorn
-   Docker and Docker Compose
-   Git and GitHub
-   Render

## Dataset

The project uses `heart.csv`, a dataset containing 1,025 records and 14
columns: 13 input features and one target column.

The target column is `target`:

-   `0`: no heart disease
-   `1`: heart disease

The 13 model input features are:

  Feature      Description
  ------------ ----------------------------------------------------
  `age`        Age
  `sex`        Sex (dataset-coded value)
  `cp`         Chest pain type
  `trestbps`   Resting blood pressure
  `chol`       Serum cholesterol
  `fbs`        Fasting blood sugar indicator
  `restecg`    Resting electrocardiographic results
  `thalach`    Maximum heart rate achieved
  `exang`      Exercise-induced angina indicator
  `oldpeak`    ST depression induced by exercise relative to rest
  `slope`      Slope of the peak exercise ST segment
  `ca`         Number of major vessels
  `thal`       Thalassemia-related dataset category

The numeric codes and category meanings follow the dataset's
conventions. They should not be interpreted as clinical guidance.

## Model Training and Evaluation

The training script uses a Scikit-learn pipeline containing:

-   `StandardScaler` for feature scaling.
-   `LogisticRegression` with `max_iter=1000` and `random_state=42`.

The dataset is split into training and testing subsets using an 80/20
split, `random_state=42`, and stratification.

### Evaluation results

  Metric               Result
  ------------------ --------
  Training samples        820
  Testing samples         205
  Accuracy             80.98%

Confusion matrix (rows = actual class; columns = predicted class):

               Predicted 0   Predicted 1
  ---------- ------------- -------------
  Actual 0              70            30
  Actual 1               9            96

These results describe performance on this particular split of the
dataset. They do not establish clinical validity or real-world
diagnostic performance. Dataset limitations, including possible
duplicate records, should be considered.

## API Endpoints

  -----------------------------------------------------------------------
  Method                  Endpoint                Purpose
  ----------------------- ----------------------- -----------------------
  `GET`                   `/health`               Checks API health and
                                                  whether the model is
                                                  loaded

  `GET`                   `/info`                 Returns model type and
                                                  input feature
                                                  information

  `POST`                  `/predict`              Returns a binary
                                                  prediction and
                                                  estimated class-1
                                                  probability

  `GET`                   `/docs`                 Interactive Swagger API
                                                  documentation
  -----------------------------------------------------------------------

### Health check

Request:

``` http
GET /health
```

Example response:

``` json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Prediction

Request:

``` http
POST /predict
Content-Type: application/json
```

Example request body:

``` json
{
  "age": 52,
  "sex": 1,
  "cp": 0,
  "trestbps": 125,
  "chol": 212,
  "fbs": 0,
  "restecg": 1,
  "thalach": 168,
  "exang": 0,
  "oldpeak": 1.0,
  "slope": 2,
  "ca": 2,
  "thal": 3
}
```

Example response shape:

``` json
{
  "heart_disease": false,
  "probability": 0.2261
}
```

The example response illustrates the API response format; actual
predictions depend on the submitted input and the deployed model
artifact. The probability is the model's estimated probability for class
`1`, not an individual's medical risk.

## Project Structure

``` text
heart-disease-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── model/
│   └── heart_model.joblib
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── explore_data.py
├── heart.csv
├── requirements.txt
└── train_model.py
```

## Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/ahaano2026-glitch/heart-disease-prediction-api.git
cd heart-disease-prediction-api
```

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS or Linux:

``` bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Start the API

``` bash
uvicorn app.main:app --reload
```

Open:

-   http://127.0.0.1:8000/docs
-   http://127.0.0.1:8000/health

The saved model file must be present at `model/heart_model.joblib`.

## Run with Docker

Build the image:

``` bash
docker compose build
```

Start the container:

``` bash
docker compose up -d
```

Check the container:

``` bash
docker compose ps
```

View logs:

``` bash
docker compose logs -f
```

Stop the container:

``` bash
docker compose down
```

When running locally, the API is available at http://localhost:8000.

## Deployment

The application is deployed to Render from the GitHub repository using
the project's Dockerfile.

The Dockerfile uses Render's `PORT` environment variable when provided,
and falls back to port `8000` for local use.

Live service: https://heart-disease-prediction-api-55s4.onrender.com

## Future Improvements

-   Add automated unit and API tests.
-   Add CI checks for linting and tests.
-   Evaluate the model with cross-validation and additional metrics.
-   Investigate duplicate records and data leakage before drawing
    conclusions about generalisation.
-   Add structured logging and improved error handling.
-   Add model versioning and reproducible training metadata.
-   Consider calibration and threshold evaluation using an appropriate
    validation strategy.

## Author

**Ahasan Anowar**

GitHub: https://github.com/ahaano2026-glitch

------------------------------------------------------------------------

If you find this project useful for learning, feel free to explore the
code and API documentation.
