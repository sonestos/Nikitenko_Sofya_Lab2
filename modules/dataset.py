"""Read and reproduce the apartment listing split used in both notebooks."""

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET = "rent_rub"
RANDOM_STATE = 42


def read_listings(path, *, as_text=False):
    options = {"sep": "\t", "encoding": "utf-8-sig"}
    if as_text:
        return pd.read_csv(path, **options, dtype=str, keep_default_na=False)
    return pd.read_csv(path, **options, decimal=".", dtype={"listing_id": "string"})


def split_listing_indices(frame, raw_frame, random_state=RANDOM_STATE):
    exact_duplicate = raw_frame.duplicated()
    missing_target = frame[TARGET].isna()
    eligible = frame.index[~exact_duplicate & ~missing_target]
    train_val, test = train_test_split(eligible, test_size=0.2, random_state=random_state)
    train, validation = train_test_split(train_val, test_size=0.2, random_state=random_state)
    return train, validation, test, exact_duplicate, missing_target
