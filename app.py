import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ------------------
# Page Config
# ------------------

st.set_page_config(
    page_title="AI Sales Forecasting Platform",
    page_icon="📈",
    layout="wide"
)

# ------------------
# Load Data
# ------------------

@st.cache_data
def load_data():
    df = pd.read_csv(
        "data/SampleSuperstore.csv",
        encoding="latin1"
    )

    df["Order Date"] = pd.to_datetime(
        df["Order Date"]
    )

    return df

df = load_data()

# ------------------
# KPIs
# ------------------

total_sales = df["Sales"].sum()

total_profit = df["Profit"].sum()

total_orders = df["Order ID"].nunique()

profit_margin = (
    total_profit / total_sales
) * 100

# ------------------
# Sidebar
# ------------------
st.sidebar.title("AI Sales Forecasting & Business Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Summary",
        "Sales Analytics",
        "Forecasting",
        "Model Evaluation",
        "Recommendations"
    ]
)

# ------------------
# EXECUTIVE SUMMARY
# ------------------

if page == "Executive Summary":

    st.title(
        "AI-Powered Sales Forecasting & Business Intelligence Platform"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales:,.0f}"
    )

    col2.metric(
        "Total Profit",
        f"${total_profit:,.0f}"
    )

    col3.metric(
        "Orders",
        f"{total_orders:,}"
    )

    col4.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    st.markdown("---")

    st.subheader("Dataset Overview")

    st.write(df.head())

    # Executive Report

    top_category = (
        df.groupby("Category")["Sales"]
        .sum()
        .idxmax()
    )

    top_region = (
        df.groupby("Region")["Sales"]
        .sum()
        .idxmax()
    )

    report_df = pd.DataFrame({
        "Metric": [
            "Total Sales",
            "Total Profit",
            "Total Orders",
            "Profit Margin (%)",
            "Top Category",
            "Top Region",
            "Best Model"
        ],
        "Value": [
            round(total_sales, 2),
            round(total_profit, 2),
            total_orders,
            round(profit_margin, 2),
            top_category,
            top_region,
            "Linear Regression"
        ]
    })
    report_df.to_csv("reports/executive_report.csv", index=False)
    csv = report_df.to_csv(index=False)

    st.download_button(
        label="📄 Download Executive Report",
        data=csv,
        file_name="executive_report.csv",
        mime="text/csv"
    )

    st.subheader("Executive Insights")

    st.write(
        "✔ Technology is the highest revenue generating category."
    )

    st.write(
    "✔ West region contributes the largest share of sales."
    )

    st.write(
        "✔ Profit margin remains above 12%."
    )

    st.write(
    "✔ Business performance indicates steady growth."
    )
    
# ------------------
# SALES ANALYTICS
# ------------------

elif page == "Sales Analytics":

    st.title("Sales Analytics")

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

    st.subheader("Monthly Sales Trend")

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    ax.plot(
        monthly_sales["Order Date"],
        monthly_sales["Sales"]
    )

    st.pyplot(fig)

    st.subheader(
        "Sales by Category"
    )

    category_sales = (
        df.groupby("Category")
        ["Sales"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    st.bar_chart(
        category_sales
    )

    st.subheader(
        "Sales by Region"
    )

    region_sales = (
        df.groupby("Region")
        ["Sales"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    st.bar_chart(
        region_sales
    )

    st.subheader("Monthly Profit Trend")

    monthly_profit = (
        df.groupby(
            pd.Grouper(
                key="Order Date",
                freq="ME"
            )
        )["Profit"]
        .sum()
        .reset_index()
    )

    fig2, ax2 = plt.subplots(
        figsize=(10,5)
    )

    ax2.plot(
        monthly_profit["Order Date"],
        monthly_profit["Profit"]
    )

    ax2.set_title(
        "Monthly Profit Trend"
    )

    st.pyplot(fig2)

    st.subheader(
        "Profit by Category"
    )

    category_profit = (
        df.groupby("Category")
        ["Profit"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    st.bar_chart(
        category_profit
    )

    st.subheader(
        "Top 10 Products"
    )

    top_products = (
        df.groupby(
            "Product Name"
        )["Sales"]
        .sum()
        .sort_values(
            ascending=False
        )
        .head(10)
    )

    st.bar_chart(
        top_products
    )

# ------------------
# FORECASTING
# ------------------

elif page == "Forecasting":

    st.title(
        "Sales Forecasting"
    )

    model = joblib.load(
        "models/sales_forecast_model.pkl"
    )

    year = st.selectbox(
        "Select Year",
        [2019, 2020, 2021]
    )

    month = st.selectbox(
        "Select Month",
        list(range(1,13))
    )

    if st.button(
        "Predict Sales"
    ):

        input_data = pd.DataFrame({
            "Year": [year],
            "Month": [month]
        })

        prediction = model.predict(
            input_data
        )[0]

        st.success(
            f"Predicted Sales: ${prediction:,.2f}"
        )

    st.info(
        "Best Performing Model: Linear Regression (R² = 0.521)"
    )

# ------------------
# MODEL EVALUATION
# ------------------

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    st.metric(
        "Best Model",
        "Linear Regression"
    )

    st.metric(
        "R² Score",
        "0.521"
    )

    st.write(
        """
        The model explains approximately
        52.1% of sales variation based on
        historical monthly sales patterns.
        """
    )

    st.image(
        "screenshots/actual_vs_predicted.png",
        caption="Actual vs Predicted Sales"
    )

# ------------------
# RECOMMENDATIONS
# ------------------

elif page == "Recommendations":

    st.title(
        "AI Business Recommendations"
    )

    category_sales = (
        df.groupby("Category")["Sales"]
        .sum()
        .sort_values(ascending=False)
    )

    region_sales = (
        df.groupby("Region")["Sales"]
        .sum()
        .sort_values(ascending=False)
    )

    category_profit = (
        df.groupby("Category")["Profit"]
        .sum()
    )

    top_category = category_sales.idxmax()

    top_region = region_sales.idxmax()

    lowest_region = region_sales.idxmin()

    least_profit_category = (
        category_profit.idxmin()
    )

    st.success(
        f"Increase inventory allocation for {top_category} products."
    )

    st.info(
        f"Focus marketing campaigns in {lowest_region} region."
    )

    st.success(
        f"Strengthen market presence in {top_region} region."
    )

    st.warning(
        f"Review pricing strategy for {least_profit_category} category."
    )


