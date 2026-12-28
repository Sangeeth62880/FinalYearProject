import math

import pytest

from assistant.context.ranking import BM25Ranker, tokenize, trigram_similarity


@pytest.mark.parametrize(("text", "tokens"), [
    ("Report_v3.PDF", ["report", "v3", "v", "3", "pdf"]),
    ("meeting-notes-2026-03.md", ["meeting", "note", "2026", "03", "md"]),
    ("IMG20260412a", ["img20260412a", "img", "20260412"]),  # The last part, "a", is a stopword.
    ("open the report", ["open", "report"]),
    ("what's this", []),
    ("ＦＩＬＥ ﬁle café", ["file", "file", "café"]),  # NFKC folds width, ligatures and accents.
    ("notes glass bus logs css", ["note", "glass", "bus", "log", "css"]),
    ("Übersicht 日本語", ["übersicht", "日本語"]),
    ("_ -- ...", []),
    ("", []),
])
def test_tokenize(text, tokens):
    assert tokenize(text) == tokens


def test_bm25_matches_a_hand_calculation():
    # 3 documents of 2, 3 and 1 words, so 2 on average. k1=1.5, b=0.75.
    ranker = BM25Ranker()
    ranker.fit(["red apple", "green apple apple", "pear"])
    # "apple": idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)
    #   doc 0: 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 2)) = 1
    #   doc 1: 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2)) = 5 / 4.0625
    # "pear": idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(8 / 3)
    #   doc 2: 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1 / 2)) = 2.5 / 1.9375
    expected = {
        2: math.log(8 / 3) * 2.5 / 1.9375,
        1: math.log(1.6) * 5 / 4.0625,
        0: math.log(1.6),
    }
    ranked = ranker.rank("apples or pear")
    assert [index for index, _ in ranked] == [2, 1, 0]
    assert dict(ranked) == pytest.approx(expected)


def test_bm25_uses_k1_and_b():
    ranker = BM25Ranker(k1=2.0, b=0.0)
    ranker.fit(["apple apple green red", "pear"])
    # Without length normalisation: ln(1 + 1.5 / 1.5) * 2 * 3 / (2 + 2)
    assert ranker.rank("apple") == [(0, pytest.approx(math.log(2) * 1.5))]


def test_bm25_scores_a_word_in_every_document_above_zero():
    ranker = BM25Ranker()
    ranker.fit(["note", "note", "note"])
    ranked = ranker.rank("note")
    assert [index for index, _ in ranked] == [0, 1, 2]
    assert all(score > 0 for _, score in ranked)


def test_bm25_leaves_out_documents_that_do_not_match():
    ranker = BM25Ranker()
    assert ranker.rank("apple") == []
    ranker.fit(["apple", "pear", ""])
    assert ranker.rank("") == []
    assert ranker.rank("the plum") == []
    assert [index for index, _ in ranker.rank("pear")] == [1]
    ranker.fit([])
    assert ranker.rank("apple") == []
    ranker.fit(["", ""])
    assert ranker.rank("apple") == []


def test_trigram_similarity():
    assert trigram_similarity("grocery", "grocery") == 1.0
    # Shared: "  g", " gr", "gro", "roc", "ry ". Not shared: "ocr", "cry", "oce", "cer", "ery".
    assert trigram_similarity("grocry", "grocery") == 0.5
    assert trigram_similarity("grocery", "grocry") == 0.5
    assert trigram_similarity("report", "invoice") == 0.0
    assert trigram_similarity("", "") == trigram_similarity("", "report") == 0.0
