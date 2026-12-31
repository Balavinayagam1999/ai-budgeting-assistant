import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from recommendation import generate_recommendations


# STEP 1: Feature Engineering 

def compute_category_ratios(df):
    categories = [
        'discretionary_spending',
        'essential_spending'
    ]

    for cat in categories:
        df[f'{cat}_ratio'] = df[cat] / df['monthly_income']

    return df



# STEP 2: Train Models to Learn Ideal Spending

def train_spending_models(df):
    categories = [
        'discretionary_spending',
        'essential_spending'
    ]

    models = {}

    df['total_monthly_expenses'] = (df['discretionary_spending'] + df['essential_spending'])

    # Features the model will learn from
    feature_cols = [
        'monthly_income',
        'savings_rate',
        'total_monthly_expenses'
    ]

    X = df[feature_cols]

    for cat in categories:
        y = df[cat]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)

        models[cat] = model

    return models, feature_cols



# STEP 3: Detect Overspending USING MODEL (not averages anymore)

def detect_overspending(user_row, models, feature_cols, threshold=1.2):
    overspending_flags = {}
    predicted_values = {}

    # Convert user input to DataFrame
    user_df = pd.DataFrame([user_row])[feature_cols]

    for cat, model in models.items():
        predicted = model.predict(user_df)[0]
        actual = user_row[cat]

        predicted_values[cat] = predicted

        overspending_flags[cat] = actual > predicted * threshold

    return overspending_flags, predicted_values


# STEP 4: Generate Recommendations (same idea, but using predictions)

def generate_recommendations(user_row, predicted_values):
    recommendations = {}

    for cat, predicted in predicted_values.items():
        actual = user_row[cat]

        if actual > predicted:
            recommendations[cat] = round(actual - predicted, 2)

    return recommendations
