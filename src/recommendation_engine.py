import pandas as pd

df = pd.read_csv(
    "data/SampleSuperstore.csv",
    encoding="latin1"
)

# Top Category
category_sales = (
    df.groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

top_category = category_sales.idxmax()

# Region Analysis
region_sales = (
    df.groupby("Region")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

top_region = region_sales.idxmax()
lowest_region = region_sales.idxmin()

# Profit Analysis
category_profit = (
    df.groupby("Category")["Profit"]
    .sum()
)

least_profit_category = (
    category_profit.idxmin()
)

print("\n===== AI BUSINESS RECOMMENDATIONS =====")
print(f"\n1. Increase inventory allocation for {top_category} products.")
print(f"\n2. Focus marketing efforts in {lowest_region} region to improve revenue.")
print(f"\n3. Continue strengthening market presence in {top_region} region.")
print(f"\n4. Review pricing and discount strategy for {least_profit_category} category.")