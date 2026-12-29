
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

# Load dataset
data = pd.read_csv("04_crop_yield.csv")

# Separate input and output
X = data.drop("yield_tonnes_hectare", axis=1)
y = data["yield_tonnes_hectare"]

# Identify columns
categorical = ["region", "crop_type"]
numerical = [col for col in X.columns if col not in categorical]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Machine Learning models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

results = {}
best_score = float("-inf")
best_model = None
best_name = ""

# Train and evaluate
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    results[name] = {
        "R2 Score": round(float(r2), 4),
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4)
    }

    print("\nModel:", name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_name = name

# Save best model
joblib.dump(best_model, "crop_yield_model.pkl")

# Save model results
with open("model_metrics.json", "w") as file:
    json.dump({
        "best_model": best_name,
        "results": results
    }, file, indent=4)

print("\n------------------------------")
print("Best Model:", best_name)
print("Best R2 Score:", round(best_score, 4))
print("Model saved successfully!")
print("------------------------------")
