from sklearn.preprocessing import StandardScaler


def encode_labels(df):
    """
    Convert labels to binary classification.
    """

    print("Encoding labels...")

    df["Label"] = df["Label"].apply(
        lambda x: 0 if x == "BENIGN" else 1
    )

    return df


def normalize_features(df):
    """
    Normalize numerical features while preserving IP columns.
    """

    print("Normalizing features...")

    ip_columns = ["Source IP", "Destination IP"]

    non_feature_cols = ["Label", "Flow ID", "Timestamp"]

    keep_cols = ip_columns + non_feature_cols

    feature_cols = [col for col in df.columns if col not in keep_cols]

    scaler = StandardScaler()

    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    return df