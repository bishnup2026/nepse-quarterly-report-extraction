import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ae3_tl.translate import contains_nepali, translate_preserving_numbers
from ae3_tl.serve.render import has_text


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
