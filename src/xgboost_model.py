from xgboost import XGBClassifier

def train_xgboost(X_train, y_train, sample_weight=None):
    model = XGBClassifier(
        eval_metric='mlogloss',
        random_state=42
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model