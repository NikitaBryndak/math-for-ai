"""Cleaning steps for the Ames housing data, Task 1 part 1a."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "AmesHousing_original.csv"
ABSENT = "Absent"
MAX_LIVING_AREA = 4000

# The basement columns, split into the ones that hold words and the ones that hold numbers
BASEMENT_WORDS = ["Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1", "BsmtFin Type 2"]
BASEMENT_NUMBERS = [
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "Bsmt Full Bath",
    "Bsmt Half Bath",
]

# The garage columns that hold words, apart from Garage Type itself
GARAGE_WORDS = ["Garage Finish", "Garage Qual", "Garage Cond"]

# The data covers house sales from 2006 to 2010, so no building date can be later than 2010
LAST_YEAR_IN_DATA = 2010

# Exterior 2nd spells three materials differently from Exterior 1st and the data documentation
EXTERIOR_2ND_SPELLINGS = {"Brk Cmn": "BrkComm", "CmentBd": "CemntBd", "Wd Shng": "WdShing"}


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


def treat_unclear_masonry_as_absent(df):
    """Give houses with missing or contradictory masonry veneer details no veneer."""
    df = df.copy()
    veneer_type = df["Mas Vnr Type"]
    veneer_area = df["Mas Vnr Area"]
    # Nothing recorded in at least one of the two columns
    missing = veneer_type.isna() | veneer_area.isna()
    # The type says there's no veneer, but an area is given
    absent_with_area = (veneer_type == ABSENT) & (veneer_area > 0)
    # A veneer type is given, but its area is 0
    type_without_area = (veneer_type != ABSENT) & (veneer_area == 0)
    # In all three cases the house keeps its place in the data but is given no veneer,
    # because that needs no averages and treats every unclear case the same way
    unclear = missing | absent_with_area | type_without_area
    df.loc[unclear, "Mas Vnr Type"] = ABSENT
    df.loc[unclear, "Mas Vnr Area"] = 0
    return df


def fill_basement_gaps_when_no_basement(df):
    """Fill the blank basement details of houses with no basement with Absent or 0."""
    df = df.copy()
    # Houses with no basement were labelled Absent by label_na_and_none_as_absent,
    # so this step has to run after it
    no_basement = df["Bsmt Qual"] == ABSENT
    # A house with no basement can't have basement words or areas, so any blank there
    # is certain to be Absent or 0, and nothing has to be estimated
    for column in BASEMENT_WORDS:
        df.loc[no_basement & df[column].isna(), column] = ABSENT
    for column in BASEMENT_NUMBERS:
        df.loc[no_basement & df[column].isna(), column] = 0
    return df


def mark_absent_garage_details_as_unknown(df):
    """Blank out garage details that say Absent on houses that do have a garage."""
    df = df.copy()
    # A house has a garage when its Garage Type is anything other than Absent
    has_garage = df["Garage Type"] != ABSENT
    # Absent there contradicts the garage being there, so the detail is really unknown,
    # and mask turns it into a blank to be estimated after the split with the other real gaps
    for column in GARAGE_WORDS:
        df[column] = df[column].mask(has_garage & (df[column] == ABSENT))
    return df


def fix_remodel_years_before_building(df):
    """Give any house remodelled before it was built its build year as its remodel year."""
    df = df.copy()
    # A house can't be remodelled before it's built, and the data uses the build year
    # as the remodel year when there was no remodel, so that's the safest correction
    too_early = df["Year Remod/Add"] < df["Year Built"]
    df.loc[too_early, "Year Remod/Add"] = df.loc[too_early, "Year Built"]
    return df


def fix_garage_years_after_the_data(df):
    """Replace any garage year later than the data's last year with the house's remodel year."""
    df = df.copy()
    # Nothing in the data was built after its last year, so a later garage year is a typo.
    # The limit isn't the sale year, because partial sales were sold before being finished,
    # so their building dates can come after the sale
    impossible = df["Garage Yr Blt"] > LAST_YEAR_IN_DATA
    # The remodel year is the latest building work on record for the house,
    # so it's the closest real date to use instead
    df.loc[impossible, "Garage Yr Blt"] = df.loc[impossible, "Year Remod/Add"]
    return df


def match_exterior_2nd_spellings(df):
    """Spell the materials in Exterior 2nd the same way as in Exterior 1st."""
    df = df.copy()
    # The same material spelled two ways would look like two different materials
    df["Exterior 2nd"] = df["Exterior 2nd"].replace(EXTERIOR_2ND_SPELLINGS)
    return df


def load_clean_data(path=DATA_PATH):
    """Load the data and run every cleaning step in order."""
    df = load_raw_data(path)
    df = use_order_as_house_number(df)
    df = remove_large_houses(df)
    df = label_na_and_none_as_absent(df)
    df = fill_garage_year_when_no_garage(df)
    df = treat_unclear_masonry_as_absent(df)
    df = fill_basement_gaps_when_no_basement(df)
    df = mark_absent_garage_details_as_unknown(df)
    # Remodel years are fixed before garage years, because the garage fix uses them
    df = fix_remodel_years_before_building(df)
    df = fix_garage_years_after_the_data(df)
    df = match_exterior_2nd_spellings(df)
    return df
