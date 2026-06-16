# Preprocessing/run_preprocessing.py

import os
import pandas as pd
from load_data import load_dataset
from clean_data import clean_dataset
from feature_engineering import encode_labels, normalize_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_PATH = os.path.join(PROJECT_ROOT, "Data/Raw/MachineLearningCVE")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "Data/Processed/cleaned_data.csv")

def main():
    print("Starting preprocessing pipeline...")

    # Load dataset
    df = load_dataset(DATA_PATH)

    # Clean dataset
    df = clean_dataset(df)

    # Encode labels (ONLY ONCE)
    df = encode_labels(df)

    # Normalize features
    df = normalize_features(df)

    # Reduce dataset size for memory safety
    print("Sampling dataset to manageable size...")
    df = df.sample(n=200000, random_state=42)

    # Save processed dataset
    print("Saving processed dataset...")
    df.to_csv(OUTPUT_PATH, index=False)

    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    main()