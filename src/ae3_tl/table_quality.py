"""Quality guard for structured report table output."""

from __future__ import annotations

from typing import Sequence


def assess_table_quality(
    tables: Sequence[Sequence[Sequence[str]]],
) -> dict[str, int | bool]:
    """Reject fragment-only output that cannot reasonably be called extracted tables."""
    cells = [
        value.strip()
        for table in tables
        for row in table
        for value in row
        if value and value.strip()
    ]
    numeric_cells = sum(any(char.isdigit() for char in value) for value in cells)
    populated_rows = sum(
        sum(bool(value.strip()) for value in row) >= 2
        for table in tables
        for row in table
    )
    return {
        "nonempty_cells": len(cells),
        "numeric_cells": numeric_cells,
        "populated_rows": populated_rows,
        "passed": len(cells) >= 8 and numeric_cells >= 3 and populated_rows >= 2,
    }
