import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("data/SampleSuperstore.csv", encoding="latin1")

# Convert dates
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Create Month-Year column
df["Month"] = df["Order Date"].dt.to_period("M")

# Monthly Sales
monthly_sales = df.groupby("Month")["Sales"].sum()

# Monthly Profit
monthly_profit = df.groupby("Month")["Profit"].sum()

# Top Categories
category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)

# Top Regions
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)

# -----------------------------
# Monthly Sales Trend
# -----------------------------
plt.figure(figsize=(10,5))
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()

# -----------------------------
# Monthly Profit Trend
# -----------------------------
plt.figure(figsize=(10,5))
monthly_profit.plot()
plt.title("Monthly Profit Trend")
plt.xlabel("Month")
plt.ylabel("Profit")
plt.tight_layout()
plt.show()

# -----------------------------
# Category Sales
# -----------------------------
plt.figure(figsize=(8,5))
category_sales.plot(kind="bar")
plt.title("Sales by Category")
plt.tight_layout()
plt.show()

# -----------------------------
# Region Sales
# -----------------------------
plt.figure(figsize=(8,5))
region_sales.plot(kind="bar")
plt.title("Sales by Region")
plt.tight_layout()
plt.show()

print("\nTop Categories")
print(category_sales)

print("\nTop Regions")
print(region_sales)