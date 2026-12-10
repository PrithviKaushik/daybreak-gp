import pandas as pd


def extrapolation_split_generator(window_df: pd.DataFrame, horizon: int):
    
    # horizon is the number of consecutive hourly steps held out in test_df that your model has to predict, ie, len(test_df). It is commonly 24 or 48 hours.
    # window_df is the dataframe containing 504 hours from the windows selected in notebooks/02-temporal-evaluation.py

    if not (
        window_df["timestamp"].is_monotonic_increasing 
        and window_df["timestamp"].is_unique
    ):
        raise ValueError("window_df timestamps must be strictly increasing")
    
    if not (0 < horizon < len(window_df)):
        raise ValueError("horizon length exceeds total rows or is negative")

    train_df = window_df.iloc[: -(horizon)].copy()
    test_df=window_df.iloc[-(horizon):].copy()

    return (train_df, test_df)