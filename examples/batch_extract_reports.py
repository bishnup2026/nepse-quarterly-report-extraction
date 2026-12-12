#!/usr/bin/env python3
"""Extract every image table in a folder and write one CSV per detected table."""

from __future__ import annotations

import argparse
import csv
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

from ae3_tl.backends import create_engine
from ae3_tl.image import service
from ae3_tl.serve.render import has_text
from ae3_tl.serve.settings import load_settings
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


def table_grid(table: dict, translate) -> list[list[str]]:
    cells = table.get("cells") or []
    rows = max((cell["row"] + cell.get("row_span", 1) for cell in cells), default=0)
    columns = max((cell["column"] + cell.get("col_span", 1) for cell in cells), default=0)
    grid = [["" for _ in range(columns)] for _ in range(rows)]
    for cell in cells:
        row = cell["row"]
        column = cell["column"]
        if row < rows and column < columns:
            text = (cell.get("text") or "").strip().replace("\r", " ").replace("\n", " ")
            grid[row][column] = translate(text)
    return grid


def write_csv(path: Path, grid: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle, lineterminator="\n").writerows(grid)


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
    os.environ["OCR_LANG"] = args.ocr_lang
    os.environ["OCR_ENGINE"] = "tesseract"

    from examples.run_local import download

    download()
    settings = load_settings()
    engine = create_engine(settings)
    translate = make_translator(enabled=not args.no_translate)
    files = image_files(folder) if args.recursive else sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        print(f"No supported image files found in {folder}")
        return 0

    manifest = []
    for source in files:
        try:
            frames = decode_frames(source)
            for frame_index, frame in enumerate(frames, start=1):
                document = service.extract(engine, settings, frame, fmt="json", rotation="auto")
                tables = document.get("tables") or []
                word_count = document.get("words", 0)
                suffix = f"_{frame_index}" if len(frames) > 1 else ""
                if not tables:
                    manifest.append((
                        str(source), frame_index, word_count, "", "no tables detected", ""
                    ))
                    print(
                        f"NO TABLES {source} (frame {frame_index}; "
                        f"Tesseract recognized {word_count} words)",
                        file=sys.stderr,
                    )
                    continue

                for table_index, table in enumerate(tables, start=1):
                    grid = table_grid(table, translate)
                    if not has_text(grid):
                        status = (
                            f"no cell text; OCR recognized {word_count} words"
                            if word_count
                            else "no cell text; OCR recognized 0 words"
                        )
                        manifest.append((
                            str(source), frame_index, word_count, table_index, status, "",
                        ))
                        print(
                            f"NO TEXT {source} (frame {frame_index}, table {table_index}; "
                            f"Tesseract recognized {word_count} words)",
                            file=sys.stderr,
                        )
                        continue

                    output = source.with_name(
                        f"{source.stem}{suffix}_table_{table_index:02d}.csv"
                    )
                    write_csv(output, grid)
                    manifest.append((
                        str(source), frame_index, word_count, table_index, "ok", str(output)
                    ))
                    print(f"WROTE {output}")
        except Exception as error:
            print(f"FAILED {source}: {error}", file=sys.stderr)
            manifest.append((str(source), "", "", "", f"error: {error}", ""))

    manifest_path = folder / "extraction_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "frame", "ocr_words", "table", "status", "csv_file"])
        writer.writerows(manifest)

    print(f"Processed {len(files)} image files.")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
