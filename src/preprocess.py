import numpy as np
import pandas as pd

def clean_data(df):
    df['date'] = pd.to_datetime(df['date'])

    # Fill numeric with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].median())

    # Fill categorical with 'Unknown'
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col].fillna('Unknown')

    return df