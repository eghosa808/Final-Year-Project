import pandas as pd


df = pd.read_csv("Data/Raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

# Print all columns with index
for i, col in enumerate(df.columns):
    print(i, col)