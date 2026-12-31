import pandas as pd

def create_features(df):
    df['expense_to_income_ratio'] = df['monthly_expense_total'] / df['monthly_income']

    # Derive stress level purely from ratio
    def assign_stress(ratio):
        if ratio < 0.75:
            return 0  # Low Stress
        elif ratio < 1.0:
            return 1  # Medium Stress
        else:
            return 2  # High Stress

    df['financial_stress_level'] = df['expense_to_income_ratio'].apply(assign_stress)

    return df