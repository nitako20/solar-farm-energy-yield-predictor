import pandas as pd
import matplotlib.pyplot as plt

files = [
    "data/POWER_Point_Daily_20220101_20221127_002d31N_100d04E_LST.csv",
    "data/POWER_Point_Daily_20230101_20231127_002d31N_100d04E_LST.csv",
    "data/POWER_Point_Daily_20240101_20241127_002d31N_100d04E_LST.csv",
    "data/POWER_Point_Daily_20250101_20251127_002d31N_100d04E_LST.csv",
    "data/POWER_Point_Daily_20260101_20261127_001d39N_103d21E_LST.csv"
]

dfs = []

for file in files:
    yearly_df = pd.read_csv(
        file,
        skiprows=13
    )

    dfs.append(yearly_df)

df = pd.concat(
    dfs,
    ignore_index=True
)

print("Total rows:", len(df))
print(df.head())

print(df.columns)

df["Date"] = pd.to_datetime(
    dict(
        year=df["YEAR"],
        month=df["MO"],
        day=df["DY"]
    )
)

print(df[["YEAR", "MO", "DY", "Date"]].head())

df = df.rename(columns={
    "ALLSKY_SFC_SW_DWN": "irradiance",
    "T2M": "temperature",
    "RH2M": "humidity",
    "WS10M": "wind_speed",
    "PS": "pressure"
})

print(df.head())

PANEL_AREA = 5000
EFFICIENCY = 0.20

df["energy_output"] = (
    df["irradiance"]
    * PANEL_AREA
    * EFFICIENCY
    * (1 - 0.004 * (df["temperature"] - 25))
)

print(df[[
    "irradiance",
    "temperature",
    "humidity",
    "wind_speed",
    "energy_output"
]].head())

X = df[[
    "irradiance",
    "temperature",
    "humidity",
    "wind_speed",
    "pressure"
]]

y = df["energy_output"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X_train, y_train)

print("Model trained successfully!")

predictions = lr.predict(X_test)

print(predictions[:5])

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

print(
    "MAE:",
    mean_absolute_error(
        y_test,
        predictions
    )
)

print(
    "R2:",
    r2_score(
        y_test,
        predictions
    )
)

plt.figure(figsize=(8,6))

plt.scatter(y_test, predictions)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Energy Output")
plt.ylabel("Predicted Energy Output")
plt.title("Linear Regression: Actual vs Predicted")

plt.savefig("plots/linear_regression_results.png")

plt.show()

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_predictions = rf.predict(X_test)

print("Random Forest Predictions:")
print(rf_predictions[:5])

rf_mae = mean_absolute_error(
    y_test,
    rf_predictions
)

rf_r2 = r2_score(
    y_test,
    rf_predictions
)

print("Random Forest MAE:", rf_mae)
print("Random Forest R2:", rf_r2)

plt.figure(figsize=(8,6))

plt.scatter(y_test, rf_predictions)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Energy Output")
plt.ylabel("Predicted Energy Output")
plt.title("Random Forest: Actual vs Predicted")

plt.savefig("plots/random_forest_results.png")

plt.show()