"""Identify NEPSE report naming fields from a source filename or OCR text."""

from __future__ import annotations

import re
import unicodedata

FILENAME_PATTERN = re.compile(
    r"^\s*(?P<nepse_id>\d+)\.?\s*[_ .-]+"
    r"(?P<quarter>Q[1-4])[_ .-]+"
    r"(?P<fy>(?:20)?\d{2,4}[-/](?:20)?\d{2,4})[_ .-]+"
    r"(?P<symbol>[A-Z][A-Z0-9.-]*)\s*$",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"(?<!\d)((?:20)?\d{2,4})\s*[-/]\s*((?:20)?\d{2,4})(?!\d)")
QUARTER_PATTERN = re.compile(
    r"\bQ\s*([1-4])\b|\b(First|Second|Third|Fourth)\s+Quarter\b",
    re.IGNORECASE,
)
ID_PATTERN = re.compile(
    r"\b(?:NEPSE\s*(?:ID|CODE|NO\.?)|ID)\s*[:#-]?\s*(\d{1,8})\b",
    re.IGNORECASE,
)
SYMBOL_PATTERN = re.compile(
    r"\b(?:company\s+)?(?:stock\s+)?(?:symbol|ticker)(?:\s+(?:code|no\.?))?"
    r"\s*[:#-]?\s*([A-Z][A-Z0-9.-]{1,9})\b",
    re.IGNORECASE,
)


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(char)) if char.isdigit() else char for char in text)


def _year_component(value: str) -> str:
    value = _ascii_digits(value)
    if value.startswith("20") and len(value) == 4:
        return value[1:]
    if len(value) == 2:
        return "0" + value
    return value


def normalize_fiscal_year(value: str) -> str | None:
    match = YEAR_PATTERN.search(_ascii_digits(value))
    if not match:
        return None
    first, second = (_year_component(part) for part in match.groups())
    if not first.isdigit() or not second.isdigit() or int(second) != int(first) + 1:
        return None
    return f"{first}-{second}"


def metadata_from_filename(stem: str) -> dict[str, str]:
    match = FILENAME_PATTERN.fullmatch(stem)
    if not match:
        return {}
    values = match.groupdict()
    return {
        "nepse_id": values["nepse_id"],
        "quarter": values["quarter"].upper().replace(" ", ""),
        "fiscal_year": normalize_fiscal_year(values["fy"]) or "",
        "symbol": values["symbol"].upper(),
    }


def metadata_from_text(text: str) -> dict[str, str]:
    text = _ascii_digits(text or "")
    result: dict[str, str] = {}
    id_match = ID_PATTERN.search(text)
    if id_match:
        result["nepse_id"] = id_match.group(1)
    quarter_match = QUARTER_PATTERN.search(text)
    if quarter_match:
        if quarter_match.group(1):
            number = quarter_match.group(1)
        else:
            number = {
                "first": "1", "second": "2", "third": "3", "fourth": "4",
            }[quarter_match.group(2).lower()]
        result["quarter"] = f"Q{number}"
    fiscal_year = normalize_fiscal_year(text)
    if fiscal_year:
        result["fiscal_year"] = fiscal_year
    symbol_match = SYMBOL_PATTERN.search(text)
    if symbol_match:
        result["symbol"] = symbol_match.group(1).upper()
    return result


def report_metadata(stem: str, ocr_text: str = "") -> dict[str, str]:
    """Prefer a complete filename; fill fields missing from the filename via OCR."""
    result = metadata_from_filename(stem)
    inferred = metadata_from_text(ocr_text)
    for field in ("nepse_id", "quarter", "fiscal_year", "symbol"):
        if not result.get(field) and inferred.get(field):
            result[field] = inferred[field]
    return result


def report_filename(metadata: dict[str, str]) -> str:
    fields = ("nepse_id", "quarter", "fiscal_year", "symbol")
    missing = [field for field in fields if not metadata.get(field)]
    if missing:
        raise ValueError(f"missing report naming fields: {', '.join(missing)}")
    return (
        f"{metadata['nepse_id']}_{metadata['quarter']}_"
        f"{metadata['fiscal_year']}_{metadata['symbol']}.csv"
    )
