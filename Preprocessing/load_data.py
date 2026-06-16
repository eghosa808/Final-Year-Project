import pandas as pd
import os


def load_dataset(data_path):

    csv_files = [f for f in os.listdir(data_path) if f.endswith(".csv")]

    dataframes = []

    for file in csv_files:
        file_path = os.path.join(data_path, file)

        print(f"Loading {file}...")

        df = pd.read_csv(file_path)

        dataframes.append(df)

    dataset = pd.concat(dataframes, ignore_index=True)

    print("All datasets merged")

    return dataset
