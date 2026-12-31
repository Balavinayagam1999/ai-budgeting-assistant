from load_data import load_dataset
from preprocess import clean_data
from feature_engineering import create_features

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from imblearn.over_sampling import SMOTE
import pandas as pd

from xgboost_model import train_xgboost

from XGRegression import XGBRegressor, joblib

from overspending import (
    compute_category_ratios,
    train_spending_models,
    detect_overspending,
    generate_recommendations
)


def main():
    df = load_dataset()
    df = clean_data(df)
    df = create_features(df)

    target = 'financial_stress_level'
    drop_cols = ['date', 'user_id', 'savings_goal_met', 'expense_to_income_ratio', target]

    X = df.drop(columns=drop_cols)
    y = df[target]

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)

    # Train model
    model = train_xgboost(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_pred_labels = le.inverse_transform(y_pred)

    print("Accuracy:", accuracy_score(y_test, y_pred_labels))

    ## OVERSPENDING 
    # Step 1: compute ratios for dataset
    df = compute_category_ratios(df)

    # Step 2: learn "normal" behavior
    models, feature_cols = train_spending_models(df)

    # Step 3: test on ONE user (example)
    user_row = df.iloc[0]

    flags, predicted = detect_overspending(user_row, models, feature_cols)

    recommendations = generate_recommendations(user_row, predicted)

    print("\nOverspending Flags:")
    print({k: bool(v) for k, v in flags.items()})

    print("\nRecommended Reductions ($):")
    print({k: float(v) for k, v in recommendations.items()})


if __name__ == "__main__":
    main()