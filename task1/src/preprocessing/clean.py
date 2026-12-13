from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent[2] / "data" / "AmesHousing_original.csv"
ABSENT = "Absent"
MAX_LIVING_AREA = 4000

def load_the_raw_data(path=DATA_PATH):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])

def use_order_as_house_number(df):
    df = df.drop(columns = "PID")
    return df.set_index("Order")

def removing_large_houses(df, mla=MAX_LIVING_AREA):
    return df[df["Gr Liv Area"] <= mla]

def label_na_and_none_as_absent(df):
    df = df.copy()
    text_columns = df.select_dtypes(exclude="number").columns
    df[text_columns] = df[text_columns].replace(["NA", "None"], ABSENT)

def load_clean_data (path=DATA_PATH):
    df = load_the_raw_data(path)
    df = use_order_as_house_number(df)
    df = removing_large_houses(df)
    df = label_na_and_none_as_absent(df)
    return df


