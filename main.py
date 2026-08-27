# src/data/validate_data.py
from src.data.load_data import load_data

def main():
    try:
        df = load_data(
            "Copy of Telco_customer_churn.csv",
            data_dir="C:/Users/a/Customer_churn_prediction_system/data"
        )
        from src.data.validate_data import validate_data
        validate_data(df)
        print("Data validated successfully.")
    except Exception as e:
        print(f"❌ Validation failed: {e}")

if __name__ == "__main__":
    main()
