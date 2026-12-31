# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""INDEX.csv summarises the per-workload applicability CSVs; keep them agreeing."""

import csv
from pathlib import Path

_BY_WORKLOAD = (
    Path(__file__).resolve().parents[2] / "applicability_results" / "by_workload"
)


def _rows(path: Path) -> list:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_index_totals_match_the_per_workload_csvs() -> None:
    ledgers = {}
    for path in _BY_WORKLOAD.glob("*.csv"):
        if path.name == "INDEX.csv":
            continue
        for row in _rows(path):
            ledgers.setdefault((path.stem, row["asic"]), []).append(row)

    expected = {}
    for key, rows in ledgers.items():
        applicable = sum(row["applicable"] == "True" for row in rows)
        expected[key] = (
            len({row["graph_name"] for row in rows}),
            len(rows),
            applicable,
            len(rows) - applicable,
        )

    indexed = {
        (row["workload"], row["asic"]): (
            int(row["graph_count"]),
            int(row["engine_attempt_rows"]),
            int(row["applicable_rows"]),
            int(row["not_applicable_rows"]),
        )
        for row in _rows(_BY_WORKLOAD / "INDEX.csv")
    }
    assert indexed == expected
