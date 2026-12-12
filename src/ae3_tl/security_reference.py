"""Company metadata lookup from NEPSE securities and stock ID CSVs."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from ae3_tl.report_metadata import report_metadata


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"reference CSV has no header: {path}")
        return [
            {
                (key or "").strip().lower(): (value or "").strip()
                for key, value in row.items()
            }
            for row in reader
        ]


def load_security_reference(
    listed_path: Path,
    stock_ids_path: Path,
) -> dict[str, dict[str, str]]:
    """Join company name/sector and symbol to the authoritative stock ID."""
    listed_path = Path(listed_path)
    stock_ids_path = Path(stock_ids_path)
    listed_rows = _read_csv(listed_path)
    stock_rows = _read_csv(stock_ids_path)

    for field in ("symbol", "name", "sector"):
        if not any(field in row for row in listed_rows):
            raise ValueError(f"{listed_path.name} must include a {field!r} column")
    for field in ("stocksymbol", "stockid"):
        if not any(field in row for row in stock_rows):
            raise ValueError(f"{stock_ids_path.name} must include a {field!r} column")

    stock_ids: dict[str, str] = {}
    for row in stock_rows:
        symbol = row.get("stocksymbol", "").upper()
        stock_id = row.get("stockid", "")
        if symbol and stock_id:
            previous = stock_ids.get(symbol)
            if previous and previous != stock_id:
                raise ValueError(f"conflicting stock IDs for symbol {symbol}")
            stock_ids[symbol] = stock_id

    securities: dict[str, dict[str, str]] = {}
    for row in listed_rows:
        symbol = row.get("symbol", "").upper()
        name = row.get("name", "")
        sector = row.get("sector", "")
        if not symbol:
            continue
        record = {
            "symbol": symbol,
            "company_name": name,
            "sector": sector,
            "nepse_id": stock_ids.get(symbol, ""),
        }
        existing = securities.get(symbol)
        if existing and (
            existing["company_name"] != name or existing["sector"] != sector
        ):
            if existing["company_name"] != name and name:
                continue
        securities[symbol] = record

    if not securities:
        raise ValueError(f"no security records found in {listed_path}")
    return securities


def _normalized_name(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()


def _symbol_in_text(symbol: str, text: str) -> bool:
    return bool(re.search(
        rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])",
        text.upper(),
    ))


def identify_security(
    stem: str,
    ocr_text: str,
    securities: dict[str, dict[str, str]],
) -> dict[str, str]:
    """Resolve the issuer, preferring filename symbols, then OCR symbol/name evidence."""
    base = report_metadata(stem, ocr_text)
    filename_candidates = [
        symbol for symbol in securities if _symbol_in_text(symbol, stem)
    ]
    filename_candidates.sort(key=len, reverse=True)

    symbol = ""
    if filename_candidates:
        symbol = filename_candidates[0]
    elif base.get("symbol") in securities:
        symbol = base["symbol"]
    else:
        normalized_ocr = f" {_normalized_name(ocr_text)} "
        name_matches = [
            record["symbol"]
            for record in securities.values()
            if record["company_name"]
            and f" {_normalized_name(record['company_name'])} " in normalized_ocr
        ]
        if len(name_matches) == 1:
            symbol = name_matches[0]
        else:
            text_candidates = [
                candidate for candidate in securities
                if len(candidate) >= 3 and _symbol_in_text(candidate, ocr_text)
            ]
            if len(text_candidates) == 1:
                symbol = text_candidates[0]

    result = {
        key: base.get(key, "")
        for key in ("quarter", "fiscal_year")
    }
    if symbol:
        result.update(securities[symbol])
    else:
        result.update({
            "symbol": "",
            "company_name": "",
            "sector": "",
            "nepse_id": "",
        })
    return result
