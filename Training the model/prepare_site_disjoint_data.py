"""Rebuild 74-label data with all known Citi Tower points excluded from training.

The historical 35k data and model are preserved. This script uses the complete
74-label columns in the inference-side copy of the training export and the
site's own cleaned point export to repair the packaged CSV formatting.
"""

from __future__ import annotations

import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
SITES = HERE / "Dataset Preparation (sites)"
TRAIN_SOURCE = HERE.parent / "Inferencing on the model" / "data" / "reference" / "Final_training_dataset (74 labels) (combined sites).csv"
TEST_SOURCE = SITES / "TestData_cititower" / "cititower_testing.csv"
TRAIN_OUT = SITES / "Corrected_training_dataset (74 labels) (CitiTower_excluded).csv"
TEST_OUT = SITES / "Corrected_testing_dataset (74 labels) (cititower).csv"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build() -> tuple[int, int, int]:
    train_fields, train_rows = read_csv(TRAIN_SOURCE)
    test_fields, test_rows = read_csv(TEST_SOURCE)
    if train_fields[0] != "bmspoint" or "bmsName" not in test_fields:
        raise ValueError("Unexpected source schema")
    labels = train_fields[1:75]
    if len(labels) != 74 or len(set(labels)) != 74:
        raise ValueError("Training source does not have 74 distinct leading labels")
    test_names = {row["bmsName"] for row in test_rows}
    if not test_names or any(not name for name in test_names):
        raise ValueError("Citi Tower source has missing point names")
    normalize = lambda name: " ".join(name.casefold().split())
    normalized_test_names = {normalize(name) for name in test_names}

    corrected_train = []
    excluded = 0
    for row in train_rows:
        if normalize(row["bmspoint"]) in normalized_test_names:
            excluded += 1
            continue
        values = {tag: row[tag] for tag in labels}
        if any(value not in ("0", "1") for value in values.values()):
            raise ValueError(f"Invalid training labels for {row['bmspoint']!r}")
        corrected_train.append({"bmspoint": row["bmspoint"], **values})

    corrected_test = []
    for row in test_rows:
        values = {tag: row[tag] if tag in test_fields else "0" for tag in labels}
        if any(value not in ("0", "1") for value in values.values()):
            raise ValueError(f"Invalid test labels for {row['bmsName']!r}")
        corrected_test.append({"bmspoint": row["bmsName"], **values})

    train_names = {normalize(row["bmspoint"]) for row in corrected_train}
    if train_names & normalized_test_names:
        raise AssertionError("Training and test point names still overlap")
    fields = ["bmspoint", *labels]
    write_csv(TRAIN_OUT, fields, corrected_train)
    write_csv(TEST_OUT, fields, corrected_test)
    return len(corrected_train), len(corrected_test), excluded


if __name__ == "__main__":
    train_count, test_count, excluded_count = build()
    print(f"Training: {train_count}; Citi Tower test: {test_count}; removed from training: {excluded_count}")
    print(f"Wrote {TRAIN_OUT} and {TEST_OUT}")
