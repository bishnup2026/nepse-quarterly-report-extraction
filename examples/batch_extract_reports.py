#!/usr/bin/env python3
"""Extract report tables and write one consolidated CSV per report image."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))

from ae3_tl import ocr
from ae3_tl.backends import create_engine
from ae3_tl.image import service
from ae3_tl.report_metadata import report_filename
from ae3_tl.security_reference import identify_security, load_security_reference
from ae3_tl.serve.render import has_text
from ae3_tl.serve.settings import load_settings
from ae3_tl.table_quality import assess_table_quality
from ae3_tl.translate import make_translator

IMAGE_EXTENSIONS = {
    ".bmp", ".gif", ".heic", ".heif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
}


def image_files(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def decode_frames(path: Path) -> list[bytes]:
    with Image.open(path) as source:
        frames = []
        for index in range(getattr(source, "n_frames", 1)):
            source.seek(index)
            frame = source.convert("RGB")
            import io
            buffer = io.BytesIO()
            frame.save(buffer, format="PNG")
            frames.append(buffer.getvalue())
    return frames


def table_grid(table: dict, translate, ocr_words: list[dict] | None = None) -> list[list[str]]:
    cells = table.get("cells") or []
    rows = max((cell["row"] + cell.get("row_span", 1) for cell in cells), default=0)
    columns = max((cell["column"] + cell.get("col_span", 1) for cell in cells), default=0)
    grid = [["" for _ in range(columns)] for _ in range(rows)]
    unused_words = list(ocr_words or [])
    for cell in cells:
        row = cell["row"]
        column = cell["column"]
        if row < rows and column < columns:
            text = (cell.get("text") or "").strip().replace("\r", " ").replace("\n", " ")
            if not text and cell.get("box"):
                x0, y0, x1, y1 = cell["box"]
                matched = []
                remaining = []
                for word in unused_words:
                    wx0, wy0, wx1, wy1 = word["bbox"]
                    center_x, center_y = (wx0 + wx1) / 2, (wy0 + wy1) / 2
                    if x0 <= center_x <= x1 and y0 <= center_y <= y1:
                        matched.append(word)
                    else:
                        remaining.append(word)
                unused_words = remaining
                matched.sort(key=lambda word: (
                    (word["bbox"][1] + word["bbox"][3]) / 2,
                    word["bbox"][0],
                ))
                text = " ".join(word["text"] for word in matched)
            grid[row][column] = translate(text)
    return grid


def words_inside_box(words: list[dict], box: list[float] | None) -> int:
    if not box:
        return 0
    x0, y0, x1, y1 = box
    return sum(
        x0 <= (word["bbox"][0] + word["bbox"][2]) / 2 <= x1
        and y0 <= (word["bbox"][1] + word["bbox"][3]) / 2 <= y1
        for word in words
    )


def ocr_text(words: list[dict]) -> str:
    lines: dict[tuple[int, int], list[dict]] = {}
    for word in words:
        key = (word.get("block_num", 0), word.get("line_num", 0))
        lines.setdefault(key, []).append(word)
    return "\n".join(
        " ".join(word["text"] for word in sorted(
            line, key=lambda word: (word["bbox"][0], word["bbox"][1])
        ))
        for _, line in sorted(lines.items())
    )


def report_tables_csv(tables: list[tuple[int, list[list[str]]]]) -> list[list[str]]:
    rows = []
    for index, grid in tables:
        if rows:
            rows.append([])
        rows.append([f"Table {index}"])
        rows.extend(grid)
    return rows


def write_csv(path: Path, grid: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle, lineterminator="\n").writerows(grid)


def manifest_row(
    source: str,
    ocr_word_count: int | str,
    tables_detected: int | str,
    cells_detected: int | str,
    words_inside_tables: int | str,
    tables_extracted: int | str,
    status: str,
    csv_file: str,
    metadata: dict[str, str] | None = None,
) -> tuple:
    metadata = metadata or {}
    return (
        source, ocr_word_count, tables_detected, cells_detected,
        words_inside_tables, tables_extracted, status, csv_file,
        metadata.get("nepse_id", ""),
        metadata.get("symbol", ""),
        metadata.get("company_name", ""),
        metadata.get("sector", ""),
        metadata.get("quarter", ""),
        metadata.get("fiscal_year", ""),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help=r"Folder containing report images (default: C:\Users\BISHNU\OneDrive - 0zk0r\Desktop\Local Extraction)",
    )
    parser.add_argument("--recursive", action="store_true", help="search subfolders")
    parser.add_argument("--no-translate", action="store_true", help="keep Nepali text")
    parser.add_argument("--ocr-lang", default="eng+nep", help="Tesseract language(s)")
    parser.add_argument(
        "--psm",
        type=int,
        default=6,
        choices=range(3, 14),
        metavar="MODE",
        help="Tesseract page segmentation mode (default: 6, uniform text block)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing CSV with the same NEPSE report filename",
    )
    parser.add_argument(
        "--diagnose-ocr",
        action="store_true",
        help="test OCR on every image and print recognized word samples without extracting tables",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        choices=range(1, 17),
        metavar="COUNT",
        help="ONNX CPU inference threads; use 1 to keep the computer responsive (default: 1)",
    )
    parser.add_argument(
        "--listed-securities",
        type=Path,
        help="securities reference CSV (default: Listed_Securities.csv in the input folder)",
    )
    parser.add_argument(
        "--stock-ids",
        type=Path,
        help="symbol-to-NEPSE-ID CSV (default: Stock_IDs.csv in the input folder)",
    )
    args = parser.parse_args()

    folder = args.folder
    if folder is None:
        folder = Path(r"C:\Users\BISHNU\OneDrive - 0zk0r\Desktop\Local Extraction")
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        print(f"Folder not found: {folder}", file=sys.stderr)
        return 2

    tesseract = shutil.which("tesseract")
    if not tesseract:
        print("Tesseract is not installed or not in PATH.", file=sys.stderr)
        return 3
    try:
        languages = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        requested = {item.strip() for item in args.ocr_lang.split("+")}
        missing = sorted(requested - set(languages.split()))
        if missing:
            print(
                "Missing Tesseract language data: " + ", ".join(missing),
                file=sys.stderr,
            )
            print(
                "Install the Tesseract Nepali traineddata (nep) and English traineddata (eng).",
                file=sys.stderr,
            )
            return 4
    except (subprocess.SubprocessError, FileNotFoundError) as error:
        print(f"Could not verify Tesseract languages: {error}", file=sys.stderr)
        return 4
    tessdata_dir = os.environ.get("OCR_TESSDATA_DIR") or os.environ.get("TESSDATA_PREFIX")
    if tessdata_dir and Path(tessdata_dir).is_dir():
        os.environ["OCR_TESSDATA_DIR"] = tessdata_dir
    os.environ["OCR_LANG"] = args.ocr_lang
    os.environ["OCR_ENGINE"] = "tesseract"
    os.environ["AE3TL_ONNX_THREADS"] = str(args.threads)

    files = image_files(folder) if args.recursive else sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        print(f"No supported image files found in {folder}")
        return 0

    if args.diagnose_ocr:
        for source in files:
            try:
                total_words = 0
                samples = []
                selected_modes = set()
                for frame in decode_frames(source):
                    with Image.open(io.BytesIO(frame)) as image:
                        words, mode, language = ocr.words_from_image_with_fallback(
                            image,
                            psm=args.psm,
                            lang=args.ocr_lang,
                        )
                    total_words += len(words)
                    selected_modes.add(f"PSM {mode}/{language}")
                    samples.extend(word["text"] for word in words)
                print(
                    f"{source.name}: {total_words} words; "
                    f"{', '.join(sorted(selected_modes)) or 'no OCR run'}"
                )
                print("  " + " ".join(samples[:40]))
            except Exception as error:
                print(f"OCR ERROR {source}: {error}", file=sys.stderr)
        return 0

    listed_path = args.listed_securities or folder / "Listed_Securities.csv"
    stock_ids_path = args.stock_ids or folder / "Stock_IDs.csv"
    if not listed_path.is_file() or not stock_ids_path.is_file():
        bundled_listed = ROOT / "data" / "Listed_Securities.csv"
        bundled_stock_ids = ROOT / "data" / "Stock_IDs.csv"
        if bundled_listed.is_file() and bundled_stock_ids.is_file():
            if args.listed_securities or args.stock_ids:
                print(
                    "A supplied reference CSV path is missing; using the bundled "
                    "reference files instead.",
                    file=sys.stderr,
                )
            else:
                print(
                    "Reference CSVs not found in the reports folder; "
                    "using the bundled NEPSE reference files.",
                    file=sys.stderr,
                )
            listed_path, stock_ids_path = bundled_listed, bundled_stock_ids
    try:
        securities = load_security_reference(listed_path, stock_ids_path)
    except (OSError, ValueError) as error:
        print(f"Could not load NEPSE reference files: {error}", file=sys.stderr)
        print(
            "Place Listed_Securities.csv and Stock_IDs.csv in the input folder, "
            "or pass --listed-securities and --stock-ids.",
            file=sys.stderr,
        )
        return 5

    from examples.run_local import download

    download()
    settings = load_settings()
    engine = create_engine(settings)
    translate = make_translator(enabled=not args.no_translate)

    manifest = []
    for source in files:
        try:
            frames = decode_frames(source)
            extracted_tables = []
            all_ocr_words = []
            total_word_count = 0
            total_detected_tables = 0
            total_detected_cells = 0
            words_inside_tables = 0
            for frame_index, frame in enumerate(frames, start=1):
                with Image.open(io.BytesIO(frame)) as image:
                    words, used_psm, used_lang = ocr.words_from_image_with_fallback(
                        image,
                        psm=args.psm,
                        lang=args.ocr_lang,
                    )
                if used_psm != args.psm or used_lang != args.ocr_lang:
                    print(
                        f"OCR fallback {source.name}: PSM {used_psm}, {used_lang}",
                        file=sys.stderr,
                    )
                all_ocr_words.extend(words)
                total_word_count += len(words)
                document = service.extract(
                    engine,
                    settings,
                    frame,
                    words_bytes=json.dumps(words).encode("utf-8") if words else None,
                    fmt="json",
                    rotation="auto",
                )
                tables = document.get("tables") or []
                total_detected_tables += len(tables)
                if not tables:
                    continue

                for table_index, table in enumerate(tables, start=1):
                    cells = table.get("cells") or []
                    total_detected_cells += len(cells)
                    words_inside_tables += words_inside_box(
                        words, table.get("model_box") or table.get("box")
                    )
                    grid = table_grid(table, translate, words)
                    if not has_text(grid):
                        continue
                    extracted_tables.append((len(extracted_tables) + 1, grid))

            metadata = identify_security(
                source.stem,
                ocr_text(all_ocr_words),
                securities,
            )
            missing = [
                field for field in ("nepse_id", "quarter", "fiscal_year", "symbol")
                if not metadata.get(field)
            ]
            if not extracted_tables:
                if total_detected_tables == 0:
                    status = (
                        f"no tables detected; OCR recognized {total_word_count} words"
                    )
                else:
                    status = (
                        f"{total_detected_tables} tables/{total_detected_cells} cells "
                        f"detected; {words_inside_tables} OCR words inside table areas; "
                        "no cell text recovered"
                    )
                manifest.append(manifest_row(
                    str(source), total_word_count, total_detected_tables,
                    total_detected_cells, words_inside_tables, "", status, "", metadata,
                ))
                print(
                    f"NO DATA {source}: {status}",
                    file=sys.stderr,
                )
                continue
            quality = assess_table_quality(
                [grid for _, grid in extracted_tables]
            )
            if not quality["passed"]:
                status = (
                    "low-quality table fragments rejected "
                    f"(cells={quality['nonempty_cells']}, "
                    f"numeric_cells={quality['numeric_cells']}, "
                    f"multi-cell_rows={quality['populated_rows']})"
                )
                manifest.append(manifest_row(
                    str(source), total_word_count, total_detected_tables,
                    total_detected_cells, words_inside_tables, 0,
                    status, "", metadata,
                ))
                print(f"NO OUTPUT {source}: {status}", file=sys.stderr)
                continue
            if missing:
                status = "missing filename metadata: " + ", ".join(missing)
                manifest.append(manifest_row(
                    str(source), total_word_count, total_detected_tables,
                    total_detected_cells, words_inside_tables, "", status, "", metadata,
                ))
                print(f"NO OUTPUT {source}: {status}", file=sys.stderr)
                continue

            output = source.with_name(report_filename(metadata))
            if output.exists() and not args.overwrite:
                status = f"output already exists; refusing to overwrite: {output.name}"
                manifest.append(manifest_row(
                    str(source), total_word_count, total_detected_tables,
                    total_detected_cells, words_inside_tables, "", status, "", metadata,
                ))
                print(f"NO OUTPUT {source}: {status}", file=sys.stderr)
                continue
            write_csv(output, report_tables_csv(extracted_tables))
            manifest.append(manifest_row(
                str(source), total_word_count, total_detected_tables,
                total_detected_cells, words_inside_tables,
                len(extracted_tables), "ok", str(output), metadata,
            ))
            print(f"WROTE {output}")
        except Exception as error:
            print(f"FAILED {source}: {error}", file=sys.stderr)
            manifest.append(manifest_row(
                str(source), "", "", "", "", "", f"error: {error}", "",
            ))

    manifest_path = folder / "extraction_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "source", "ocr_words", "tables_detected", "cells_detected",
            "ocr_words_inside_tables", "tables_extracted", "status", "csv_file",
            "nepse_id", "symbol", "company_name", "sector", "quarter", "fiscal_year",
        ])
        writer.writerows(manifest)

    print(f"Processed {len(files)} image files.")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
