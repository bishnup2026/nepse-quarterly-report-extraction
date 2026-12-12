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
from ae3_tl.security_reference import identify_security, load_security_reference
from ae3_tl.table_quality import assess_table_quality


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


def test_ocr_requests_tsv_without_external_config_file(monkeypatch):
    class ImageStub:
        size = (1200, 1600)
        width = 1200
        height = 1600

    output = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth"
        "\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t10\t20\t30\t10\t95.0\tNational\n"
    )
    calls = []
    monkeypatch.setattr(ocr, "_readable", lambda image: image)

    def fake_run(image, *args):
        calls.extend(args)
        return output

    monkeypatch.setattr(ocr, "_run", fake_run)
    words = ocr.words_from_image(ImageStub(), psm=6, lang="eng")

    assert words[0]["text"] == "National"
    assert ["-c", "tessedit_create_tsv=1"] == calls[:2]
    assert "tsv" not in calls


def test_security_reference_maps_symbol_to_nepse_id_and_company(tmp_path):
    listed = tmp_path / "Listed_Securities.csv"
    listed.write_text(
        "SN,Name ,Symbol ,Status ,Sector \n"
        "27,National Life Insurance Co. Ltd.,NLICL,Active,Life Insurance\n",
        encoding="utf-8",
    )
    ids = tmp_path / "Stock_IDs.csv"
    ids.write_text(
        "stockSymbol,stockId\nNLICL,178\n",
        encoding="utf-8",
    )
    reference = load_security_reference(listed, ids)
    metadata = identify_security("178. Q1 082-083_NLICL", "", reference)
    assert metadata == {
        "quarter": "Q1",
        "fiscal_year": "082-083",
        "symbol": "NLICL",
        "company_name": "National Life Insurance Co. Ltd.",
        "sector": "Life Insurance",
        "nepse_id": "178",
    }


def test_security_reference_finds_symbol_in_ocr_name(tmp_path):
    listed = tmp_path / "Listed_Securities.csv"
    listed.write_text(
        "SN,Name,Symbol,Status,Sector\n"
        "244,Crest Micro Life Insurance Limited,CREST,Active,Life Insurance\n",
        encoding="utf-8",
    )
    ids = tmp_path / "Stock_IDs.csv"
    ids.write_text("stockSymbol,stockId\nCREST,9252\n", encoding="utf-8")
    reference = load_security_reference(listed, ids)
    metadata = identify_security(
        "1770862576-crest",
        "First Quarter FY 2082/83 Crest Micro Life Insurance Limited",
        reference,
    )
    assert metadata["nepse_id"] == "9252"
    assert metadata["symbol"] == "CREST"
    assert metadata["quarter"] == "Q1"
    assert metadata["fiscal_year"] == "082-083"


def test_quality_guard_rejects_fragment_only_tables():
    result = assess_table_quality([[
        ["Audited", "AfthgendofTmmediate", "Quarter"],
    ]])
    assert result["passed"] is False


def test_quality_guard_accepts_populated_financial_table():
    result = assess_table_quality([[
        ["Particulars", "Current Year", "Previous Year"],
        ["Premium income", "1,234,567", "1,111,222"],
        ["Net profit", "234,567", "200,000"],
    ]])
    assert result["passed"] is True
