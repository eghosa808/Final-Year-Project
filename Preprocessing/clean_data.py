import numpy as np


def clean_dataset(df):
    """
    Clean CICIDS dataset.
    """

    print("Cleaning dataset...")

    # remove spaces from column names
    df.columns = df.columns.str.strip()

    # replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    # drop missing rows
    df = df.dropna()

    print("Cleaning complete")

    return df