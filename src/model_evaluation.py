import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load Data
df = pd.read_csv(
    "data/SampleSuperstore.csv",
    encoding="latin1"
)

df["Order Date"] = pd.to_datetime(
    df["Order Date"]
)

# Monthly Sales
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

# Features
monthly_sales["Year"] = (
    monthly_sales["Order Date"].dt.year
)

monthly_sales["Month"] = (
    monthly_sales["Order Date"].dt.month
)

X = monthly_sales[
    ["Year", "Month"]
]

y = monthly_sales["Sales"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Score
r2 = r2_score(y_test, y_pred)
print(f"R² Score: {r2:.3f}")
# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Sales")
plt.plot(y_pred, label="Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Records")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.savefig("screenshots/actual_vs_predicted.png", bbox_inches="tight")
plt.show()