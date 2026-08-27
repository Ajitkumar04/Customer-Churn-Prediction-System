# src/data/validate_data.py
import pandas as pd
from src.data.load_data import load_data

REQUIRED_COLUMNS = [
    'CustomerID', 'Count', 'Country', 'State', 'City', 'Zip Code',
    'Lat Long', 'Latitude', 'Longitude', 'Gender', 'Senior Citizen',
    'Partner', 'Dependents', 'Tenure Months', 'Phone Service',
    'Multiple Lines', 'Internet Service', 'Online Security',
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
    'Monthly Charges', 'Total Charges', 'Churn Label', 'Churn Value',
    'Churn Score', 'CLTV', 'Churn Reason'
]

NUMERIC_COLUMNS = [
    "Tenure Months", "Monthly Charges", "Total Charges",
    "Churn Value", "Churn Score", "CLTV"
]

def validate_data(df: pd.DataFrame) -> bool:
    """Run validation checks on the dataset."""
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        print(f"⚠️ Warning: {duplicate_count} duplicate rows found.")

    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        print("⚠️ Missing values found:")
        print(missing_values)

    if df["Churn Score"].isnull().any():
        raise ValueError("Target column 'Churn Score' contains missing values.")

    for col in NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' should be numeric but is {df[col].dtype}.")

    print("✅ Data validation successful.")
    return True


def main():
    try:
        df = load_data(
            "Copy of Telco_customer_churn.csv",
            data_dir="C:/Users/a/Customer_churn_prediction_system/data"
        )
        validate_data(df)
        print("Data validated successfully.")
    except Exception as e:
        print(f"❌ Validation failed: {e}")


if __name__ == "__main__":
    main()
