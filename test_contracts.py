from unittest.mock import patch

from evaluate import run
from ingestion import DATA, index
from retrieval import Retriever, select_quote


def test_unique_citations_and_verbatim_lines():
    for mode in ["clause", "paragraph"]:
        clauses = index(strategy=mode)
        assert len({c.citation for c in clauses}) == len(clauses)
        for c in clauses:
            text = (DATA / c.source).read_text().splitlines()
            assert c.text == "\n".join(text[c.start - 1 : c.end])


def test_first_sentence_stays_in_body():
    c = Retriever().evidence("What monthly uptime is guaranteed?")
    assert c.section == "1" and "99.9%" in c.text and "99.9%" not in c.title


def test_unknown_and_empty():
    for q in ["", "Who is the guitarist?", "How many puppies?"]:
        assert Retriever().evidence(q) is None
    assert Retriever([]).evidence("uptime") is None


def test_filter_and_exact_quote():
    c = Retriever().evidence("monthly uptime guarantee")
    assert not Retriever().search("uptime", source="absent")
    with patch("google.genai.Client") as mock:
        call = mock.return_value.__enter__.return_value.models.generate_content
        call.return_value.text = "100% uptime"
        assert select_quote("uptime", c, "placeholder") is None
        call.return_value.text = "99.9% monthly uptime"
        assert select_quote("uptime", c, "placeholder") in c.text


def test_eval():
    for mode in ["clause", "paragraph"]:
        assert float(run(mode, "hybrid")[3][:-1]) >= 75
