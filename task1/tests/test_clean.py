"""Tests for the cleaning steps in clean.py, Task 1 part 1a.

Run from the repo folder with `python -m task1.tests.test_clean`
(use `py` or `python3` instead if `python` isn't found).
"""

import csv

from task1.src.preprocessing.clean import (
    ABSENT,
    BASEMENT_NUMBERS,
    BASEMENT_WORDS,
    DATA_PATH,
    EXTERIOR_2ND_SPELLINGS,
    GARAGE_WORDS,
    LAST_YEAR_IN_DATA,
    MAX_LIVING_AREA,
    fill_basement_gaps_when_no_basement,
    fill_garage_year_when_no_garage,
    fix_garage_years_after_the_data,
    fix_remodel_years_before_building,
    label_na_and_none_as_absent,
    load_clean_data,
    load_raw_data,
    mark_absent_garage_details_as_unknown,
    match_exterior_2nd_spellings,
    remove_large_houses,
    treat_unclear_masonry_as_absent,
    use_order_as_house_number,
)

# Read the raw and cleaned tables once, so every test can share them
RAW = load_raw_data()
CLEAN = load_clean_data()

# De Cock's paper says 5 houses are over 4000 square feet
NUMBER_OF_LARGE_HOUSES = 5


def count_in_file(column, value):
    """Count how often a value appears in one column of the data file, read as plain text."""
    # The csv module never turns a word into a missing value,
    # so this count doesn't depend on the pandas settings being tested
    with open(DATA_PATH, newline="", encoding="utf-8") as file:
        return sum(row[column] == value for row in csv.DictReader(file))


def test_load_raw_data_keeps_na_and_none_as_words():
    """Check that loading keeps every NA and None from the file as words."""
    # Pool QC has as many NA words as the plain text file does
    assert (RAW["Pool QC"] == "NA").sum() == count_in_file("Pool QC", "NA")
    # Mas Vnr Type has as many None words as the plain text file does
    assert (RAW["Mas Vnr Type"] == "None").sum() == count_in_file("Mas Vnr Type", "None")


def test_load_raw_data_only_treats_empty_cells_as_missing():
    """Check that only empty cells count as missing and number columns stay numbers."""
    # Lot Frontage has exactly as many gaps as the file has empty cells in that column
    assert RAW["Lot Frontage"].isna().sum() == count_in_file("Lot Frontage", "")
    # The column is still stored as decimal numbers rather than text
    assert RAW["Lot Frontage"].dtype.kind == "f"


def test_use_order_as_house_number_swaps_ids_for_row_labels():
    """Check that PID is dropped and Order becomes the row labels."""
    numbered = use_order_as_house_number(RAW)
    # Neither ID is left as a column the network could see
    assert "PID" not in numbered.columns
    assert "Order" not in numbered.columns
    # The row labels are exactly the Order numbers, in the same order as the file
    assert list(numbered.index) == list(RAW["Order"])
    # Every house number appears once, so each number finds exactly one house
    assert numbered.index.is_unique


def test_remove_large_houses_drops_the_five_largest():
    """Check that the houses over 4000 square feet are removed and nothing else."""
    smaller = remove_large_houses(RAW)
    # Exactly the 5 large houses from De Cock's paper are gone
    assert len(smaller) == len(RAW) - NUMBER_OF_LARGE_HOUSES
    # No house left is over the limit
    assert smaller["Gr Liv Area"].max() <= MAX_LIVING_AREA


def test_label_na_and_none_as_absent_replaces_both_words():
    """Check that every NA and None in the text columns becomes Absent."""
    labelled = label_na_and_none_as_absent(RAW)
    text = labelled.select_dtypes(exclude="number")
    # Neither word is left in any text column
    assert not text.isin(["NA", "None"]).any().any()
    # Every NA in Pool QC became Absent, so the two counts match
    assert (labelled["Pool QC"] == ABSENT).sum() == (RAW["Pool QC"] == "NA").sum()


def test_label_na_and_none_as_absent_leaves_empty_cells_alone():
    """Check that relabelling leaves the empty cells, and the table passed in, unchanged."""
    before = RAW.copy()
    labelled = label_na_and_none_as_absent(RAW)
    # The same number of empty cells before and after
    assert labelled.isna().sum().sum() == RAW.isna().sum().sum()
    # The table passed in is exactly as it was, because the function works on a copy
    assert RAW.equals(before)


def test_fill_garage_year_when_no_garage_uses_the_build_year():
    """Check that every house with no garage gets its build year as its garage year."""
    labelled = label_na_and_none_as_absent(RAW)
    filled = fill_garage_year_when_no_garage(labelled)
    no_garage = labelled["Garage Type"] == ABSENT
    # Each house with no garage now has a garage year equal to its build year
    assert (filled.loc[no_garage, "Garage Yr Blt"] == filled.loc[no_garage, "Year Built"]).all()


def test_fill_garage_year_when_no_garage_leaves_houses_with_garages_alone():
    """Check that houses with a garage, and the table passed in, are left unchanged."""
    labelled = label_na_and_none_as_absent(RAW)
    before = labelled.copy()
    filled = fill_garage_year_when_no_garage(labelled)
    has_garage = labelled["Garage Type"] != ABSENT
    # Houses with a garage keep their garage year, including any blank ones for a later step
    assert filled.loc[has_garage, "Garage Yr Blt"].equals(labelled.loc[has_garage, "Garage Yr Blt"])
    # The table passed in is exactly as it was, because the function works on a copy
    assert labelled.equals(before)


def test_treat_unclear_masonry_as_absent_makes_type_and_area_agree():
    """Check that afterwards every house's veneer type and area agree, with no blanks left."""
    labelled = label_na_and_none_as_absent(RAW)
    fixed = treat_unclear_masonry_as_absent(labelled)
    veneer_type = fixed["Mas Vnr Type"]
    veneer_area = fixed["Mas Vnr Area"]
    # Neither column has a blank left
    assert veneer_type.notna().all()
    assert veneer_area.notna().all()
    # A house has no veneer exactly when its veneer area is 0
    assert ((veneer_type == ABSENT) == (veneer_area == 0)).all()


def test_treat_unclear_masonry_as_absent_leaves_clear_houses_alone():
    """Check that houses with clear veneer details, and the table passed in, are unchanged."""
    labelled = label_na_and_none_as_absent(RAW)
    before = labelled.copy()
    fixed = treat_unclear_masonry_as_absent(labelled)
    veneer_type = labelled["Mas Vnr Type"]
    veneer_area = labelled["Mas Vnr Area"]
    # Clear houses either have no veneer and an area of 0, or a veneer type and an area above 0
    no_veneer = (veneer_type == ABSENT) & (veneer_area == 0)
    real_veneer = veneer_type.notna() & (veneer_type != ABSENT) & (veneer_area > 0)
    clear = no_veneer | real_veneer
    columns = ["Mas Vnr Type", "Mas Vnr Area"]
    # Those houses keep exactly the veneer details they had
    assert fixed.loc[clear, columns].equals(labelled.loc[clear, columns])
    # The table passed in is exactly as it was, because the function works on a copy
    assert labelled.equals(before)


def test_fill_basement_gaps_when_no_basement_gives_absent_and_zeros():
    """Check that every house with no basement has Absent and 0 in all its basement details."""
    labelled = label_na_and_none_as_absent(RAW)
    filled = fill_basement_gaps_when_no_basement(labelled)
    no_basement = filled["Bsmt Qual"] == ABSENT
    # Every basement word of a house with no basement is Absent
    assert (filled.loc[no_basement, BASEMENT_WORDS] == ABSENT).all().all()
    # Every basement number of a house with no basement is 0
    assert (filled.loc[no_basement, BASEMENT_NUMBERS] == 0).all().all()


def test_fill_basement_gaps_when_no_basement_leaves_other_houses_alone():
    """Check that all other houses, and the table passed in, are left unchanged."""
    labelled = label_na_and_none_as_absent(RAW)
    before = labelled.copy()
    filled = fill_basement_gaps_when_no_basement(labelled)
    # Every other house either has a basement or has unknown basement details
    other_houses = labelled["Bsmt Qual"] != ABSENT
    columns = BASEMENT_WORDS + BASEMENT_NUMBERS
    # Those houses keep every basement detail they had, including blanks left for a later step
    assert filled.loc[other_houses, columns].equals(labelled.loc[other_houses, columns])
    # The table passed in is exactly as it was, because the function works on a copy
    assert labelled.equals(before)


def test_mark_absent_garage_details_as_unknown_removes_the_contradictions():
    """Check that no house with a garage has a garage detail saying Absent afterwards."""
    labelled = label_na_and_none_as_absent(RAW)
    marked = mark_absent_garage_details_as_unknown(labelled)
    has_garage = marked["Garage Type"] != ABSENT
    # Absent never appears in the garage details of a house that has a garage
    assert not (marked.loc[has_garage, GARAGE_WORDS] == ABSENT).any().any()


def test_mark_absent_garage_details_as_unknown_changes_nothing_else():
    """Check that only Absent details can change, only to blank, and the table passed in is kept."""
    labelled = label_na_and_none_as_absent(RAW)
    before = labelled.copy()
    marked = mark_absent_garage_details_as_unknown(labelled)
    was = labelled[GARAGE_WORDS]
    now = marked[GARAGE_WORDS]
    # Every detail that wasn't Absent is exactly as it was, including blanks left for later
    not_absent = was != ABSENT
    assert now[not_absent].equals(was[not_absent])
    # Every detail that was Absent is either still Absent or now blank
    was_absent = now[was == ABSENT]
    assert (was_absent.isna() | (was_absent == ABSENT)).all().all()
    # Houses with no garage still say Absent in every garage detail
    no_garage = labelled["Garage Type"] == ABSENT
    assert (now.loc[no_garage] == ABSENT).all().all()
    # The table passed in is exactly as it was, because the function works on a copy
    assert labelled.equals(before)


def test_fix_remodel_years_before_building_uses_the_build_year():
    """Check that no remodel year is left before the build year, and nothing else changes."""
    before = RAW.copy()
    fixed = fix_remodel_years_before_building(RAW)
    # Every remodel year is now the build year or later
    assert (fixed["Year Remod/Add"] >= fixed["Year Built"]).all()
    # Houses whose remodel year was already possible keep it
    was_fine = RAW["Year Remod/Add"] >= RAW["Year Built"]
    assert fixed.loc[was_fine, "Year Remod/Add"].equals(RAW.loc[was_fine, "Year Remod/Add"])
    # The corrected houses now have their build year as their remodel year
    assert (fixed.loc[~was_fine, "Year Remod/Add"] == RAW.loc[~was_fine, "Year Built"]).all()
    # The table passed in is exactly as it was, because the function works on a copy
    assert RAW.equals(before)


def test_fix_garage_years_after_the_data_uses_the_remodel_year():
    """Check that no garage year is left after the data's last year, and nothing else changes."""
    before = RAW.copy()
    fixed = fix_garage_years_after_the_data(RAW)
    # The last year in the data really is the latest year any house was sold
    assert RAW["Yr Sold"].max() == LAST_YEAR_IN_DATA
    # No garage year is later than the last year the data covers
    assert not (fixed["Garage Yr Blt"] > LAST_YEAR_IN_DATA).any()
    # Houses whose garage year was possible, or blank, keep it
    was_fine = ~(RAW["Garage Yr Blt"] > LAST_YEAR_IN_DATA)
    assert fixed.loc[was_fine, "Garage Yr Blt"].equals(RAW.loc[was_fine, "Garage Yr Blt"])
    # The corrected houses now have their remodel year as their garage year
    assert (fixed.loc[~was_fine, "Garage Yr Blt"] == RAW.loc[~was_fine, "Year Remod/Add"]).all()
    # The table passed in is exactly as it was, because the function works on a copy
    assert RAW.equals(before)


def test_match_exterior_2nd_spellings_uses_the_exterior_1st_spellings():
    """Check that Exterior 2nd only uses spellings from Exterior 1st, apart from Other."""
    before = RAW.copy()
    fixed = match_exterior_2nd_spellings(RAW)
    # Other is a real material code, and in this data it only appears in Exterior 2nd
    assert set(fixed["Exterior 2nd"]) - set(fixed["Exterior 1st"]) == {"Other"}
    # Values that weren't misspelled are unchanged
    kept = ~RAW["Exterior 2nd"].isin(list(EXTERIOR_2ND_SPELLINGS))
    assert fixed.loc[kept, "Exterior 2nd"].equals(RAW.loc[kept, "Exterior 2nd"])
    # The table passed in is exactly as it was, because the function works on a copy
    assert RAW.equals(before)


def test_load_clean_data_runs_every_step():
    """Check that the full cleaning run gives the expected table."""
    # The large houses are gone, and PID and Order are no longer columns
    assert CLEAN.shape == (len(RAW) - NUMBER_OF_LARGE_HOUSES, RAW.shape[1] - 2)
    assert CLEAN.index.name == "Order"
    # No house is over the limit, and the words NA and None have been relabelled
    assert CLEAN["Gr Liv Area"].max() <= MAX_LIVING_AREA
    assert not CLEAN.select_dtypes(exclude="number").isin(["NA", "None"]).any().any()
    # Every house with no pool area is labelled Absent in Pool QC
    assert (CLEAN["Pool QC"] == ABSENT).sum() == (CLEAN["Pool Area"] == 0).sum()
    # Every house with no garage has a garage year
    assert CLEAN.loc[CLEAN["Garage Type"] == ABSENT, "Garage Yr Blt"].notna().all()
    # Every house's veneer type and area are filled in and agree
    assert CLEAN[["Mas Vnr Type", "Mas Vnr Area"]].notna().all().all()
    assert ((CLEAN["Mas Vnr Type"] == ABSENT) == (CLEAN["Mas Vnr Area"] == 0)).all()
    # Every house with no basement has Absent and 0 in all its basement details
    no_basement = CLEAN["Bsmt Qual"] == ABSENT
    assert (CLEAN.loc[no_basement, BASEMENT_WORDS] == ABSENT).all().all()
    assert (CLEAN.loc[no_basement, BASEMENT_NUMBERS] == 0).all().all()
    # No house with a garage has a garage detail saying Absent
    has_garage = CLEAN["Garage Type"] != ABSENT
    assert not (CLEAN.loc[has_garage, GARAGE_WORDS] == ABSENT).any().any()
    # No remodel year is before the build year, and no garage year is after the data's last year
    assert (CLEAN["Year Remod/Add"] >= CLEAN["Year Built"]).all()
    assert not (CLEAN["Garage Yr Blt"] > LAST_YEAR_IN_DATA).any()
    # Exterior 2nd uses the same spellings as Exterior 1st, apart from Other
    assert set(CLEAN["Exterior 2nd"]) - set(CLEAN["Exterior 1st"]) == {"Other"}


if __name__ == "__main__":
    # Run every test in file order when this file is run directly, without pytest
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")
