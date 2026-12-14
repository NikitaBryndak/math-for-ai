"""Cleaning steps for the Ames housing data, Task 1 part 1a."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "AmesHousing_original.csv"
ABSENT = "Absent"
MAX_LIVING_AREA = 4000


def load_raw_data(path=DATA_PATH):
    """Load the raw Ames housing data."""
    # Only empty cells count as missing, so the words NA and None stay as words
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def use_order_as_house_number(df):
    """Drop the PID column and use Order as the row index."""
    # PID is only an ID number, so it says nothing about the price
    df = df.drop(columns="PID")
    return df.set_index("Order")


def remove_large_houses(df, max_area=MAX_LIVING_AREA):
    """Remove houses with more than max_area square feet of living area, as De Cock suggests."""
    return df[df["Gr Liv Area"] <= max_area]


def label_na_and_none_as_absent(df):
    """Replace every NA and None in the text columns with Absent."""
    df = df.copy()
    text_columns = df.select_dtypes(exclude="number").columns
    df[text_columns] = df[text_columns].replace(["NA", "None"], ABSENT)
    return df


def fill_garage_year_when_no_garage(df):
    """Give every house with no garage its build year as its garage year."""
    df = df.copy()
    # Houses with no garage were labelled Absent by label_na_and_none_as_absent,
    # so this step has to run after it
    no_garage = (df["Garage Type"] == ABSENT) & df["Garage Yr Blt"].isna()
    # A blank would stop the network, and 0 would turn into a huge outlier after scaling,
    # so the build year stands in, while Garage Type still says there's no garage
    df.loc[no_garage, "Garage Yr Blt"] = df.loc[no_garage, "Year Built"]
    return df


def load_clean_data(path=DATA_PATH):
    """Load the data and run every cleaning step in order."""
    df = load_raw_data(path)
    df = use_order_as_house_number(df)
    df = remove_large_houses(df)
    df = label_na_and_none_as_absent(df)
    df = fill_garage_year_when_no_garage(df)
    return df


