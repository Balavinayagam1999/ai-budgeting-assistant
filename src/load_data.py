import pandas as pd
import os

def load_dataset(path="../data/personal_finance_tracker_dataset.csv"):
    df = pd.read_csv(path)
    print("Loaded dataset:", df.shape)
    return df