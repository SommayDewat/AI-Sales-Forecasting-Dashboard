import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

# Load Dataset
df = pd.read_csv("data/SampleSuperstore.csv", encoding="latin1")
df["Order Date"] = pd.to_datetime(df["Order Date"])
monthly_sales = (
    df.groupby(
        pd.Grouper(
            key="Order Date",
            freq="ME"
        )
    )["Sales"]
    .sum()
    .reset_index()
)
monthly_sales["Year"] = monthly_sales["Order Date"].dt.year
monthly_sales["Month"] = monthly_sales["Order Date"].dt.month

X = monthly_sales[["Year", "Month"]]
y = monthly_sales["Sales"]

model = LinearRegression()
model.fit(X, y)
joblib.dump(model, "models/sales_forecast_model.pkl")
print("Model Saved Successfully!")