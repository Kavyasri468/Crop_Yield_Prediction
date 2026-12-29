
from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
import joblib
import json
import os

app = Flask(__name__)

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATHS = [
    os.path.join(BASE_DIR, "04_crop_yield.csv"),
    os.path.join(BASE_DIR, "dataset", "04_crop_yield.csv")
]

MODEL_PATH = os.path.join(BASE_DIR, "crop_yield_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

# Load dataset
data_path = next(
    (path for path in DATA_PATHS if os.path.exists(path)),
    None
)

if data_path is None:
    raise FileNotFoundError("04_crop_yield.csv not found!")

data = pd.read_csv(data_path)

# Target column
target = "yield_tonnes_hectare"

# Input columns
features = [
    "region",
    "crop_type",
    "rainfall_mm",
    "temperature_c",
    "soil_nitrogen",
    "soil_phosphorus",
    "soil_potassium",
    "irrigation_hours_week"
]

# Separate numerical and categorical columns
numeric_columns = [
    "rainfall_mm",
    "temperature_c",
    "soil_nitrogen",
    "soil_phosphorus",
    "soil_potassium",
    "irrigation_hours_week"
]

categorical_columns = ["region", "crop_type"]

# Load trained model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model file not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

# Load model metrics
metrics = {}

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as file:
        metrics = json.load(file)

# Get dropdown values
regions = sorted(data["region"].dropna().unique().tolist())
crops = sorted(data["crop_type"].dropna().unique().tolist())

# Calculate default values safely
default_values = {}

for column in numeric_columns:
    numeric_data = pd.to_numeric(data[column], errors="coerce")
    default_values[column] = float(numeric_data.median())


# HTML page
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Crop Yield Prediction</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        body {
            font-family: Arial;
            background: #eaf5e9;
            margin: 0;
            padding: 30px;
        }

        .container {
            max-width: 650px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 15px #cccccc;
        }

        h1 {
            text-align: center;
            color: #247a35;
        }

        label {
            display: block;
            margin-top: 15px;
            font-weight: bold;
        }

        input, select {
            width: 100%;
            padding: 12px;
            margin-top: 7px;
            box-sizing: border-box;
            border: 1px solid #cccccc;
            border-radius: 7px;
        }

        button {
            width: 100%;
            padding: 14px;
            margin-top: 25px;
            background: #278b3c;
            color: white;
            border: none;
            border-radius: 7px;
            font-size: 17px;
            cursor: pointer;
        }

        button:hover {
            background: #176b2b;
        }

        .result {
            margin-top: 25px;
            padding: 20px;
            background: #e1f5e3;
            border-radius: 10px;
            text-align: center;
            color: #176b2b;
        }

        .error {
            color: red;
            text-align: center;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>🌱 Crop Yield Prediction</h1>

    <p style="text-align:center">
        Predict agricultural crop yield using Machine Learning.
    </p>

    <form action="/predict" method="POST">

        <label>Region</label>
        <select name="region" required>
            {% for region in regions %}
            <option value="{{ region }}"
            {% if selected_region == region %}selected{% endif %}>
                {{ region }}
            </option>
            {% endfor %}
        </select>

        <label>Crop Type</label>
        <select name="crop_type" required>
            {% for crop in crops %}
            <option value="{{ crop }}"
            {% if selected_crop == crop %}selected{% endif %}>
                {{ crop }}
            </option>
            {% endfor %}
        </select>

        <label>Rainfall (mm)</label>
        <input type="number" step="any" name="rainfall_mm"
        value="{{ values.rainfall_mm }}" required>

        <label>Temperature (°C)</label>
        <input type="number" step="any" name="temperature_c"
        value="{{ values.temperature_c }}" required>

        <label>Soil Nitrogen</label>
        <input type="number" step="any" name="soil_nitrogen"
        value="{{ values.soil_nitrogen }}" required>

        <label>Soil Phosphorus</label>
        <input type="number" step="any" name="soil_phosphorus"
        value="{{ values.soil_phosphorus }}" required>

        <label>Soil Potassium</label>
        <input type="number" step="any" name="soil_potassium"
        value="{{ values.soil_potassium }}" required>

        <label>Irrigation Hours per Week</label>
        <input type="number" step="any"
        name="irrigation_hours_week"
        value="{{ values.irrigation_hours_week }}" required>

        <button type="submit">Predict Crop Yield</button>

    </form>

    {% if prediction is not none %}
    <div class="result">
        <h2>🌾 Prediction Result</h2>
        <h1>{{ prediction }} tonnes/hectare</h1>
        <p>Estimated Crop Yield</p>
    </div>
    {% endif %}

    {% if error %}
    <p class="error">{{ error }}</p>
    {% endif %}

</div>

</body>
</html>
"""


@app.route("/")
def home():

    return render_template_string(
        HTML_PAGE,
        regions=regions,
        crops=crops,
        values=default_values,
        prediction=None,
        error=None,
        selected_region=regions[0],
        selected_crop=crops[0]
    )


@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_data = {
            "region": request.form["region"],
            "crop_type": request.form["crop_type"],
            "rainfall_mm": float(request.form["rainfall_mm"]),
            "temperature_c": float(request.form["temperature_c"]),
            "soil_nitrogen": float(request.form["soil_nitrogen"]),
            "soil_phosphorus": float(request.form["soil_phosphorus"]),
            "soil_potassium": float(request.form["soil_potassium"]),
            "irrigation_hours_week": float(
                request.form["irrigation_hours_week"]
            )
        }

        input_df = pd.DataFrame([input_data], columns=features)

        result = model.predict(input_df)[0]

        prediction = round(float(result), 2)

        return render_template_string(
            HTML_PAGE,
            regions=regions,
            crops=crops,
            values=input_data,
            prediction=prediction,
            error=None,
            selected_region=input_data["region"],
            selected_crop=input_data["crop_type"]
        )

    except Exception as e:

        return render_template_string(
            HTML_PAGE,
            regions=regions,
            crops=crops,
            values=default_values,
            prediction=None,
            error=str(e),
            selected_region=regions[0],
            selected_crop=crops[0]
        )


if __name__ == "__main__":
    app.run(debug=True)

