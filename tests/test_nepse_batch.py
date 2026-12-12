import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ae3_tl.translate import contains_nepali, translate_preserving_numbers
from ae3_tl.serve.render import has_text
from ae3_tl import ocr
from ae3_tl.report_metadata import (
    metadata_from_filename,
    metadata_from_text,
    report_filename,
)


def test_contains_nepali():
    assert contains_nepali("कुल आय")
    assert not contains_nepali("Total income")


def test_numbers_and_symbols_are_preserved():
    def translate(text):
        return text.replace("कुल आय", "Total income")

    result = translate_preserving_numbers(
        "कुल आय NPR १२३,४५६ रु. ५%",
        translate,
    )
    assert result.startswith("Total income")
    assert "NPR" in result
    assert "१२३,४५६" in result
    assert "रु." in result
    assert "५%" in result


def test_empty_table_is_not_treated_as_extracted_text():
    assert not has_text([["", "  "], [""]])
    assert has_text([["", " २,५०० "]])


def test_report_filename_metadata():
    metadata = metadata_from_filename("188._Q1_083-084_LICN")
    assert metadata == {
        "nepse_id": "188",
        "quarter": "Q1",
        "fiscal_year": "083-084",
        "symbol": "LICN",
    }
    assert report_filename(metadata) == "188_Q1_083-084_LICN.csv"


def test_report_metadata_can_be_inferred_from_ocr():
    metadata = metadata_from_text(
        "NEPSE ID: 188. First Quarter FY 2082/83. Stock Symbol: LICN"
    )
    assert metadata == {
        "nepse_id": "188",
        "quarter": "Q1",
        "fiscal_year": "082-083",
        "symbol": "LICN",
    }


def test_ocr_retries_with_an_alternate_segmentation_mode(monkeypatch):
    calls = []

    def fake_words(_image, psm, lang):
        calls.append((psm, lang))
        count = 0 if psm == 6 else 12
        return [{"confidence": 0.8}] * count

    monkeypatch.setattr(ocr, "words_from_image", fake_words)
    words, mode, language = ocr.words_from_image_with_fallback(
        object(), psm=6, lang="eng+nep"
    )
    assert len(words) == 12
    assert mode == 11
    assert language == "eng+nep"
    assert calls == [(6, "eng+nep"), (11, "eng+nep")]
