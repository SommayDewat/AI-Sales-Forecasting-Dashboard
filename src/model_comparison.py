import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import r2_score

# Load Data
df = pd.read_csv(
    "data/SampleSuperstore.csv",
    encoding="latin1"
)

df["Order Date"] = pd.to_datetime(
    df["Order Date"]
)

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression
lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_score = r2_score(
    y_test,
    lr_pred
)

# Random Forest
rf = RandomForestRegressor(
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_score = r2_score(
    y_test,
    rf_pred
)

print("\n===== MODEL COMPARISON =====")

print(
    f"Linear Regression R²: {lr_score:.3f}"
)

print(
    f"Random Forest R²: {rf_score:.3f}"
)

if rf_score > lr_score:
    print(
        "\nBest Model: Random Forest"
    )
else:
    print(
        "\nBest Model: Linear Regression"
    )