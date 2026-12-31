import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.pipeline         import Pipeline
from sklearn.compose          import ColumnTransformer
from sklearn.impute           import SimpleImputer
from sklearn.preprocessing    import OrdinalEncoder, StandardScaler
from sklearn.metrics          import mean_squared_error, mean_absolute_error, r2_score
from xgboost                  import XGBRegressor
from load_data import load_dataset 
import joblib

dataFrame = load_dataset()

df = dataFrame.copy() # makes a copy to avoid any changes made to affect original data set

# Feature Engineering
TARGET = "actual_savings"

# Only keep these columns
selected_features = ["monthly_income", "monthly_expense_total"]

X = df[selected_features]
y = df[TARGET]

num_cols = selected_features  # both are numeric
cat_cols = []                 # no categorical columns

# Training Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val   = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

# Preprocessing — numeric only since no categoricals
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
], remainder="drop")

# Build Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )),
])

# Pre-transform val set
preprocessor_only = Pipeline([("preprocessor", preprocessor)])
preprocessor_only.fit(X_train, y_train)
X_val_transformed = preprocessor_only.transform(X_val)

pipeline.fit(
    X_train, y_train,
    model__eval_set=[(X_val_transformed, y_val)],
    model__verbose=100,
)

best_n = pipeline.named_steps["model"].best_iteration
print(f"\nBest iteration: {best_n}")

joblib.dump(pipeline, "finance_model.joblib")
print("Model saved.")