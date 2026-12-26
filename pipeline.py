import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SCALE_COLS = ["Time", "Amount_log", "hour_of_day", "time_diff"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("Time").copy()
    out["Amount_log"] = np.log1p(out["Amount"].clip(lower=0))
    out["hour_of_day"] = (out["Time"] // 3600) % 24
    out["time_diff"] = out["Time"].diff().fillna(0).clip(lower=0)
    return out


def load_and_split(url: str = DATA_URL, test_size: float = 0.2, random_state: int = 42):
    df = pd.read_csv(url)
    df_feat = add_features(df)

    X = df_feat.drop(columns=["Class", "Amount"])
    y = df_feat["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), SCALE_COLS)],
        remainder="passthrough",
    )
    return X_train, X_test, y_train, y_test, preprocessor
