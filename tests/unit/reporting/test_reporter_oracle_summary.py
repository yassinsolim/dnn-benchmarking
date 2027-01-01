# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for the suite-wide oracle comparison summary on Reporter."""

import io

from dnn_benchmarking.reporting import Reporter


class TestOracleSummary:
    """The one line that says what engine tuning bought across the suite."""

    def test_geomean_speedup_over_tuned_rows(self) -> None:
        """Per-row speedups collapse to their geometric mean."""
        output = io.StringIO()
        reporter = Reporter(output=output)

        # geomean of 2x and 8x is 4x
        reporter.print_oracle_summary([2.0, 8.0], no_search_rows=0)

        line = output.getvalue()
        assert "2 engine rows tuned" in line
        assert "geomean speedup 4.00x" in line
        assert "excluded" not in line

    def test_a_single_row_is_its_own_geomean(self) -> None:
        output = io.StringIO()
        Reporter(output=output).print_oracle_summary([1.5], no_search_rows=3)

        line = output.getvalue()
        assert "1 engine rows tuned" in line
        assert "geomean speedup 1.50x" in line
        assert "3 row(s) excluded" in line

    def test_no_search_anywhere_prints_why_there_is_no_speedup(self) -> None:
        output = io.StringIO()
        Reporter(output=output).print_oracle_summary([], no_search_rows=7)

        line = output.getvalue()
        assert "no tuning alternatives available" in line
        assert "7 engine rows" in line
        assert "no speedup reported" in line
        assert "geomean" not in line

    def test_no_rows_at_all_prints_nothing(self) -> None:
        output = io.StringIO()
        Reporter(output=output).print_oracle_summary([], no_search_rows=0)

        assert output.getvalue() == ""
