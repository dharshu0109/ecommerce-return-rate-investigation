import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_ind
from scipy.stats import zscore

import warnings
warnings.filterwarnings("ignore")

# Load dataset
df = pd.read_csv(r"c:\Users\acer\Downloads\Ecommerce_Consumer_Behavior_Analysis_Data.csv")

# Display first 5 rows
print(df.head())

# Display dataset shape
print(df.shape)

# Display columns
print(df.columns)
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())
# Duplicate Records
duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

# Remove Duplicates
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:")
print(df.shape)

# Total Orders
total_orders = len(df)

print("\nTotal Orders:", total_orders)

# Return Rate Distribution
print("\nReturn Rate Distribution:")
print(df["Return_Rate"].value_counts())

# Return Percentage
return_percentage = (
    df["Return_Rate"].value_counts(normalize=True) * 100
)

print("\nReturn Percentage:")
print(return_percentage)

print("\nDataset Info:")
df.info()
print(df.columns.tolist())
print("\nDescriptive Statistics:")
print(df.describe())
# Numeric columns only
numeric_df = df.select_dtypes(include=['int64', 'float64'])

print("\nDESCRIPTIVE STATISTICS:")
print(numeric_df.describe())

print("\nMEDIAN VALUES:")
print(numeric_df.median())

print("\nQUARTILES:")
print(numeric_df.quantile([0.25, 0.50, 0.75]))

print("\nAVERAGE AGE:")
print(df["Age"].mean())

print("\nSTANDARD DEVIATION:")
print(numeric_df.std())


# Correlation Heatmap

numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

# Save image to images folder
plt.savefig("images/correlation_heatmap.png")
print("Heatmap saved successfully")

# PHASE 3 - RETURN PATTERN INVESTIGATION

# Category vs Return Rate
plt.figure(figsize=(10,5))
sns.countplot(data=df, x="Purchase_Category", hue="Return_Rate")
plt.title("Category vs Return Rate")
plt.xticks(rotation=45)
plt.savefig("images/category_vs_return_rate.png")
plt.show()

print("Category vs Return Rate Graph Saved")


# Price vs Return Rate
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Return_Rate", y="Purchase_Amount")
plt.title("Price vs Return Rate")
plt.savefig("images/price_vs_return_rate.png")
plt.show()

print("Price vs Return Rate Graph Saved")


# Delivery Time vs Return Rate
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Return_Rate", y="Time_to_Decision")
plt.title("Delivery Time vs Return Rate")
plt.savefig("images/delivery_time_vs_return_rate.png")
plt.show()

print("Delivery Time vs Return Rate Graph Saved")


# Discount vs Return Rate
plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Discount_Used", hue="Return_Rate")
plt.title("Discount vs Return Rate")
plt.savefig("images/discount_vs_return_rate.png")
plt.show()

print("Discount vs Return Rate Graph Saved")


# Customer Rating vs Return Rate
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Return_Rate", y="Product_Rating")
plt.title("Customer Rating vs Return Rate")
plt.savefig("images/customer_rating_vs_return_rate.png")
plt.show()

print("Customer Rating vs Return Rate Graph Saved")

plt.figure(figsize=(8,5))

sns.histplot(df['Purchase_Amount'], bins=20, kde=True)

plt.title("Purchase Amount Distribution")
plt.xlabel("Purchase Amount")
plt.ylabel("Count")

plt.savefig("images/purchase_amount_distribution.png")

plt.show()
plt.figure(figsize=(6,5))

sns.countplot(data=df, x='Gender')

plt.title("Gender Distribution")

plt.savefig("images/gender_distribution.png")

print("Gender graph saved successfully")

plt.show()
plt.figure(figsize=(8,5))

sns.histplot(df['Customer_Satisfaction'], bins=10)

plt.title("Customer Satisfaction Analysis")
plt.xlabel("Customer Satisfaction")
plt.ylabel("Count")

plt.savefig("images/customer_satisfaction.png")

print("Customer Satisfaction Graph Saved")

plt.show()
plt.figure(figsize=(8,5))

sns.countplot(x='Return_Rate', data=df)

plt.title("Return Rate Analysis")
plt.xlabel("Return Rate")
plt.ylabel("Count")

plt.savefig("images/return_rate_analysis.png")

print("Return Rate Graph Saved")

plt.show()
plt.figure(figsize=(8,5))

sns.countplot(x='Purchase_Channel', data=df)

plt.title("Purchase Channel Analysis")
plt.xlabel("Purchase Channel")
plt.ylabel("Count")

plt.xticks(rotation=45)

plt.savefig("images/purchase_channel_analysis.png")

print("Purchase Channel Graph Saved")

plt.show()
# =========================
# PROJECT REPORT GENERATION
# =========================

with open("reports/project_report.txt", "w", encoding="utf-8") as f:

    f.write("E-COMMERCE CONSUMER BEHAVIOR ANALYSIS\n")
    f.write("=" * 50 + "\n\n")

    # Basic Information
    f.write(f"Total Customers : {len(df)}\n")
    f.write(f"Total Columns   : {len(df.columns)}\n\n")

    # Dataset Columns
    f.write("COLUMN NAMES\n")
    f.write("-" * 30 + "\n")

    for col in df.columns:
        f.write(f"{col}\n")

    f.write("\n")

    # Missing Values
    f.write("MISSING VALUES\n")
    f.write("-" * 30 + "\n")
    f.write(str(df.isnull().sum()))
    f.write("\n\n")

    # Data Types
    f.write("DATA TYPES\n")
    f.write("-" * 30 + "\n")
    f.write(str(df.dtypes))
    f.write("\n\n")

    # Purchase Category Distribution
    f.write("PURCHASE CATEGORY DISTRIBUTION\n")
    f.write("-" * 30 + "\n")
    f.write(str(df["Purchase_Category"].value_counts()))
    f.write("\n\n")

    # Gender Distribution
    f.write("GENDER DISTRIBUTION\n")
    f.write("-" * 30 + "\n")
    f.write(str(df["Gender"].value_counts()))
    f.write("\n\n")

    # Purchase Channel Distribution
    f.write("PURCHASE CHANNEL DISTRIBUTION\n")
    f.write("-" * 30 + "\n")
    f.write(str(df["Purchase_Channel"].value_counts()))
    f.write("\n\n")

    # Return Rate Distribution
    f.write("RETURN RATE DISTRIBUTION\n")
    f.write("-" * 30 + "\n")
    f.write(str(df["Return_Rate"].value_counts()))
    f.write("\n\n")

    # Customer Satisfaction Distribution
    f.write("CUSTOMER SATISFACTION DISTRIBUTION\n")
    f.write("-" * 30 + "\n")
    f.write(str(df["Customer_Satisfaction"].value_counts()))
    f.write("\n\n")

    # Conclusion
    f.write("PROJECT CONCLUSION\n")
    f.write("-" * 30 + "\n")
    f.write("Customer behavior data was analyzed successfully.\n")
    f.write("Various visualizations were generated.\n")
    f.write("Purchase patterns, customer satisfaction,\n")
    f.write("return behavior, and shopping preferences were studied.\n")

print("Project Report Generated Successfully")

# PHASE 4 - OUTLIER ANALYSIS


print("\nPHASE 4 - OUTLIER ANALYSIS")

# Numeric columns only
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# -------------------------
# IQR METHOD
# -------------------------

Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)

IQR = Q3 - Q1

outliers = (
    (numeric_df < (Q1 - 1.5 * IQR))
    |
    (numeric_df > (Q3 + 1.5 * IQR))
)

print("\nIQR OUTLIERS COUNT:")
print(outliers.sum())


# Z-SCORE METHOD

from scipy.stats import zscore

z_scores = np.abs(zscore(numeric_df))

outlier_rows = (z_scores > 3).any(axis=1)

print("\nZ-SCORE OUTLIERS COUNT:")
print(outlier_rows.sum())

# HIGH RETURN CUSTOMERS

if "Return_Rate" in df.columns:
    print("\nHIGH RETURN CUSTOMERS:")

    high_return = df[df["Return_Rate"] >= df["Return_Rate"].median()]

    print("Count :", len(high_return))


# PURCHASE AMOUNT BOXPLOT


if "Purchase_Amount" in df.columns:

    plt.figure(figsize=(8,5))

    sns.boxplot(y=df["Purchase_Amount"])

    plt.title("Purchase Amount Outlier Detection")

    plt.savefig("images/purchase_amount_outlier_boxplot.png")

    print("Purchase Amount Outlier Boxplot Saved")

    plt.show()


# AGE BOXPLOT

if "Age" in df.columns:

    plt.figure(figsize=(8,5))

    sns.boxplot(y=df["Age"])

    plt.title("Age Outlier Detection")

    plt.savefig("images/age_outlier_boxplot.png")

    print("Age Outlier Boxplot Saved")

    plt.show()

print("\nPHASE 4 COMPLETED SUCCESSFULLY")

# PHASE 5 - HYPOTHESIS TESTING


print("\nPHASE 5 - HYPOTHESIS TESTING")

# Customers who returned
returned = df[df["Return_Rate"] == 1]["Time_to_Decision"]

# Customers who did not return
not_returned = df[df["Return_Rate"] == 0]["Time_to_Decision"]

# T-Test
t_stat, p_value = ttest_ind(returned, not_returned)

print("\nT-Test Results")
print("T Statistic =", t_stat)
print("P Value =", p_value)

# Interpretation
alpha = 0.05

if p_value < alpha:
    print("\nReject Null Hypothesis (H0)")
    print("Delivery delay significantly impacts return behavior.")
else:
    print("\nFail to Reject Null Hypothesis (H0)")
    print("Delivery delay has no significant impact on return behavior.")
    
# PHASE 6 - CUSTOMER SEGMENTATION


print("\nPHASE 6 - CUSTOMER SEGMENTATION")

# High Return Customers
if "Return_Rate" in df.columns:

    high_return_customers = df[df["Return_Rate"] >= 1]

    print("\nHigh Return Customers:")
    print("Count =", len(high_return_customers))


# Discount Driven Customers
if "Discount_Used" in df.columns:

    discount_customers = df[df["Discount_Used"] == True]

    print("\nDiscount Driven Customers:")
    print("Count =", len(discount_customers))


# Premium Customers
if "Purchase_Amount" in df.columns:

    purchase_amount = pd.to_numeric(
        df["Purchase_Amount"],
        errors="coerce"
    )

    premium_customers = df[
        purchase_amount > purchase_amount.median()
    ]

    print("\nPremium Customers:")
    print("Count =", len(premium_customers))
# Delayed Delivery Customers
if "Time_to_Decision" in df.columns:

    delayed_customers = df[
        df["Time_to_Decision"] >
        df["Time_to_Decision"].median()
    ]

    print("\nDelayed Delivery Customers:")
    print("Count =", len(delayed_customers))


# Low Rating Customers
if "Customer_Satisfaction" in df.columns:

    low_rating_customers = df[
        df["Customer_Satisfaction"] < 5
    ]

    print("\nLow Rating Customers:")
    print("Count =", len(low_rating_customers))



# SEGMENT VISUALIZATION


segment_counts = {
    "High Return": len(high_return_customers),
    "Discount Driven": len(discount_customers),
    "Premium": len(premium_customers),
    "Delayed Delivery": len(delayed_customers),
    "Low Rating": len(low_rating_customers)
}

plt.figure(figsize=(8,5))

plt.bar(segment_counts.keys(), segment_counts.values())

plt.title("Customer Segmentation")

plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.savefig("images/customer_segmentation.png")

print("\nCustomer Segmentation Graph Saved")

plt.show()

print("\nPHASE 6 COMPLETED SUCCESSFULLY")
# ====================================
# PHASE 7 - BUSINESS INSIGHTS
# ====================================

print("\nPHASE 7 - BUSINESS INSIGHTS")

print("\n1. Which factors contribute most to returns?")

return_corr = numeric_df.corr()["Return_Rate"].sort_values(ascending=False)

print(return_corr)

print("\n2. Which categories are risky?")

if "Purchase_Category" in df.columns:

    risky_categories = df.groupby("Purchase_Category")["Return_Rate"].mean()

    print(risky_categories.sort_values(ascending=False))

print("\n3. Does delayed delivery increase return probability?")

if "Time_to_Decision" in df.columns:
 
    delayed_return = df.groupby("Return_Rate")["Time_to_Decision"].mean()

    print(delayed_return)

print("\n4. Which customer groups need intervention?")

print("- High Return Customers")
print("- Low Rating Customers")
print("- Delayed Delivery Customers")

print("\n5. What actions should operations team take?")

print("- Improve delivery speed")
print("- Reduce product quality issues")
print("- Provide better customer support")
print("- Offer targeted discounts")
print("- Monitor high return categories")

print("\nPHASE 7 COMPLETED SUCCESSFULLY")