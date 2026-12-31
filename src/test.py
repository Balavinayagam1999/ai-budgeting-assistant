import joblib
import pandas as pd

# Load the trained model
pipeline = joblib.load("finance_model.joblib")

# Define the person you want to predict for
person = {
    "monthly_income": 2700,
    "monthly_expense_total": 3200,
}

new_data = pd.DataFrame([person])

# Predict monthly savings
monthly_savings = pipeline.predict(new_data)[0]

# Project over 12 months
annual_savings = monthly_savings * 12

print(f"Predicted monthly savings : ${monthly_savings:,.2f}")
print(f"Projected 12-month balance: ${annual_savings:,.2f}")
print(f"Status: {'Saving' if annual_savings > 0 else 'In deficit'}")