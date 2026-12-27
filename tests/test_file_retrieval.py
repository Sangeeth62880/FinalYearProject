import os
from dataclasses import replace
from pathlib import Path

import pytest

from assistant.config import Config
from assistant.context.file_retrieval import (
    DEFAULT_RETRIEVAL,
    FileIndex,
    RetrievalConfig,
    candidate_files,
    mentions,
    named_paths,
)
from assistant.tools.registry import build_registry

NOW = 1_800_000_000.0
DAY = 86_400


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "home"
    root.mkdir()
    return root


def make(root, *names, age_days=0.0):
    """Create empty files, or folders for names that end in "/"."""
    paths = []
    for name in names:
        path = root / name
        if name.endswith("/"):
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        os.utime(path, (NOW - age_days * DAY,) * 2)
        paths.append(path)
    return paths


def retrieve(root, request, **kwargs):
    return candidate_files(request, FileIndex([root]), now=NOW, **kwargs)


def names(root, retrieval):
    return [c.path.relative_to(root).as_posix() for c in retrieval.candidates]


def tied(root, retrieval):
    return [path.relative_to(root).as_posix() for path in retrieval.tied]


# FileIndex


def test_index_holds_files_and_folders_with_metadata(root):
    [file] = make(root, "docs/work/a.txt", age_days=3)
    entries = FileIndex([root]).entries
    assert [(e.path, e.is_dir, e.folders) for e in entries] == [
        (root / "docs", True, ()),
        (root / "docs/work", True, ("docs",)),
        (file, False, ("docs", "work")),
    ]
    assert entries[-1].mtime == NOW - 3 * DAY


def test_index_skips_hidden_escaping_and_special_entries(root):
    make(root, "note.txt", ".note", ".git/config", "docs/")
    make(root.parent, "outside/secret.txt", "home_evil/secret.txt")
    links = {
        "to_file": root / "note.txt",
        "to_folder": root / "docs",
        "to_hidden": root / ".git" / "config",
        "to_hidden_folder": root / ".git",
        "to_outside": root.parent / "outside" / "secret.txt",
        "to_outside_folder": root.parent / "outside",
        "to_sibling": root.parent / "home_evil" / "secret.txt",
        "dangling": root / "nope",
        "loop": root / "loop",
        "docs/up": root,
    }
    for name, target in links.items():
        (root / name).symlink_to(target)
    os.mkfifo(root / "pipe")
    found = [e.path.relative_to(root).as_posix() for e in FileIndex([root]).entries]
    # Links to folders are listed but not followed.
    assert found == ["docs", "docs/up", "note.txt", "to_file", "to_folder"]


def test_index_refresh(root):
    [old] = make(root, "old.txt")
    index = FileIndex([root])
    [new] = make(root, "new.txt")
    old.unlink()
    assert [e.path for e in index.entries] == [old]
    index.refresh()
    assert [e.path for e in index.entries] == [new]


@pytest.mark.parametrize("inner_first", [True, False])
def test_index_of_overlapping_roots(root, inner_first):
    make(root, "docs/a.txt")
    roots = [root / "docs", root] if inner_first else [root, root / "docs"]
    entries = FileIndex(roots).entries
    assert [(e.path, e.folders) for e in entries] == [
        (root / "docs", ()), (root / "docs/a.txt", ("docs",)),
    ]


def test_index_of_one_folder(root):
    make(root, "docs/work/a.txt", "docs/b.txt", ".git/c.txt")
    index = FileIndex([root], root / "docs/work")
    assert [(e.path, e.folders) for e in index.entries] == [
        (root / "docs/work/a.txt", ("docs", "work")),
    ]
    index.refresh()
    assert len(index.entries) == 1
    assert FileIndex([root], root / ".git").entries == ()
    with pytest.raises(PermissionError):
        FileIndex([root], root.parent)


def test_index_logs_and_skips_unreadable_folders(root, monkeypatch, caplog):
    make(root, "locked/a.txt", "open/b.txt")
    scandir = os.scandir

    def deny_locked(path):
        if os.path.basename(path) == "locked":
            raise PermissionError(13, "Permission denied", path)
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny_locked)
    assert [e.path for e in FileIndex([root]).entries] == [root / "open", root / "open/b.txt"]
    assert "Permission denied" in caplog.text


def test_file_contents_are_not_read(root, monkeypatch):
    make(root, "notes.txt")

    def deny(*args, **kwargs):
        raise AssertionError("a file was opened")

    for target in ("builtins.open", "io.open", "os.open"):
        monkeypatch.setattr(target, deny)
    assert names(root, retrieve(root, "notes")) == ["notes.txt"]


# candidate_files


@pytest.mark.parametrize("request_text", ["", "   ", "what is this", "holiday photos"])
def test_nothing_to_find(root, request_text):
    make(root, "report.pdf", "docs/")
    result = retrieve(root, request_text)
    assert (result.candidates, result.tied) == ((), ())


def test_empty_index(root):
    result = retrieve(root, "open the latest report.pdf")
    assert (result.candidates, result.tied) == ((), ())


def test_typo(root):
    make(root, "docs/grocery list.txt", "docs/report.pdf")
    result = retrieve(root, "open the grocry one")
    assert names(root, result) == ["docs/grocery list.txt"]
    assert result.candidates[0].score == pytest.approx(DEFAULT_RETRIEVAL.trigram_weight * 0.5)


def test_short_and_unlike_words_do_not_match_as_typos(root):
    make(root, "cats.txt", "profit.txt")
    assert names(root, retrieve(root, "caty")) == ["cats.txt"]
    assert names(root, retrieve(root, "cta")) == []
    assert names(root, retrieve(root, "cot")) == []  # Similar to "cat", but only 3 characters.
    assert names(root, retrieve(root, "problem")) == []  # Similarity 0.3 to "profit".


def test_parent_folder_names_count(root):
    make(root, "projects/bar/README.md", "projects/foo/README.md")
    result = retrieve(root, "read the foo readme", k=2)
    assert names(root, result) == ["projects/foo/README.md", "projects/foo"]
    assert result.tied == ()


def test_name_counts_more_than_folder(root):
    make(root, "budget/a1.txt", "money/budget.txt", "budget/b1.txt")
    assert names(root, retrieve(root, "budget"))[:2] == ["budget", "money/budget.txt"]


def test_combined_score_is_the_weighted_sum(root):
    make(root, "work/report.pdf", age_days=7)
    config = RetrievalConfig(
        name_weight=1, path_weight=10, trigram_weight=100, extension_weight=1000,
        recency_weight=10_000, recency_half_days=7,
    )
    # The only file has the best name and folder scores, and a word in common.
    scores = {c.path.name: c.score for c in
              retrieve(root, "latest work report pdf", config=config).candidates}
    assert scores["report.pdf"] == pytest.approx(1111 + 10_000 * 0.5)


def test_min_score(root):
    make(root, "report.pdf")
    [candidate] = retrieve(root, "report").candidates
    at_score = replace(DEFAULT_RETRIEVAL, min_score=candidate.score)
    above = replace(DEFAULT_RETRIEVAL, min_score=candidate.score + 0.01)
    assert len(retrieve(root, "report", config=at_score).candidates) == 1
    assert retrieve(root, "report", config=above).candidates == ()
    zero = replace(DEFAULT_RETRIEVAL, min_score=0.0)
    assert retrieve(root, "invoice", config=zero).candidates == ()


@pytest.mark.parametrize(("word", "found"), [
    ("pdf", ["b.PDF"]), ("PDFs", ["b.PDF"]),
    ("markdown", ["c.markdown", "d.md"]), ("md", ["d.md", "c.markdown"]),
    ("text", ["a.txt"]), ("txt", ["a.txt"]),
])
def test_named_file_type(root, word, found):
    make(root, "a.txt", "b.PDF", "c.markdown", "d.md", "e.csv", "folder.md/", "folder.txt/")
    result = retrieve(root, f"open my {word} file", k=10)
    files = [c.path.name for c in result.candidates if not c.is_dir]
    assert files == found


def test_a_folder_has_no_file_type(root):
    make(root, "a.md/", "b.md")
    assert names(root, retrieve(root, "open the markdown file")) == ["b.md"]


def test_named_file_type_breaks_a_tie(root):
    make(root, "summary.md", "summary.txt")
    assert len(retrieve(root, "the summary").tied) == 2
    result = retrieve(root, "the summary in markdown")
    assert names(root, result) == ["summary.md", "summary.txt"]
    assert result.tied == ()


@pytest.mark.parametrize("word", ["latest", "newest", "recent", "last"])
def test_recency_words(root, word):
    make(root, "report_a1.pdf", age_days=60)
    make(root, "report_b1.pdf", age_days=1)
    result = retrieve(root, f"open the {word} report")
    assert names(root, result) == ["report_b1.pdf", "report_a1.pdf"]
    assert result.tied == ()


def test_recency_does_not_count_without_a_recency_word(root):
    make(root, "report_a1.pdf", age_days=60)
    make(root, "report_b1.pdf", age_days=1)
    result = retrieve(root, "open the report")
    assert names(root, result) == ["report_a1.pdf", "report_b1.pdf"]
    assert len(result.tied) == 2


def test_recency_depends_on_now(root):
    make(root, "report.pdf", age_days=0)
    index = FileIndex([root])
    scores = [
        candidate_files("latest report", index, now=NOW + days * DAY).candidates[0].score
        for days in (-5, 0, 7, 700)  # -5: a modification time in the future is just recent.
    ]
    assert scores[0] == scores[1] > scores[2] > scores[3]
    half = DEFAULT_RETRIEVAL.recency_weight / 2
    assert scores[1] - scores[2] == pytest.approx(half)


def test_equal_scores_are_ordered_by_path(root):
    make(root, "b/note.txt", "a/note.txt", "c/note.txt")
    for _ in range(2):
        assert names(root, retrieve(root, "note")) == ["a/note.txt", "b/note.txt", "c/note.txt"]


def test_k_limits_candidates_but_not_ties(root):
    make(root, *(f"note {i}.txt" for i in range(7)))
    result = retrieve(root, "note")
    assert names(root, result) == [f"note {i}.txt" for i in range(5)]
    assert len(result.tied) == 7
    assert len(retrieve(root, "note", k=1).candidates) == 1


# Ambiguity


def test_versions_are_tied(root):
    make(root, "docs/report_v2.pdf", "docs/report_v3.pdf", "docs/invoice.pdf")
    result = retrieve(root, "open the report")
    assert tied(root, result) == ["docs/report_v2.pdf", "docs/report_v3.pdf"]


@pytest.mark.parametrize("request_text", [
    "open report_v3.pdf", "open REPORT_V3.PDF!", 'open "report_v3.pdf".',
    "open docs/report_v3.pdf", "is report_v3.pdf's date right",
])
def test_full_name_is_not_tied(root, request_text):
    make(root, "docs/report_v2.pdf", "docs/report_v3.pdf")
    wide = replace(DEFAULT_RETRIEVAL, tie_margin=1.0)
    result = retrieve(root, request_text, config=wide)
    assert names(root, result)[0] == "docs/report_v3.pdf"
    assert result.tied == ()


def test_full_name_is_first_even_with_a_lower_score(root):
    make(root, "a.txt", "b.txt", "c.txt", "meeting agenda/meeting agenda.md")
    result = retrieve(root, "copy the meeting agenda headings to a.txt")
    assert result.candidates[0].path == root / "a.txt"
    assert result.candidates[0].score < result.candidates[1].score
    assert result.tied == ()


def test_full_name_that_two_files_have_is_tied(root):
    make(root, "bar/README.md", "foo/readme.md")
    assert tied(root, retrieve(root, "open readme.md")) == ["bar/README.md", "foo/readme.md"]


def test_folder_with_the_same_name_does_not_make_a_full_name_ambiguous(root):
    make(root, "a/plan.txt/", "b/plan.txt", "c/plan_old.txt")
    result = retrieve(root, "open plan.txt")
    assert names(root, result)[0] == "b/plan.txt"
    assert result.tied == ()


@pytest.mark.parametrize("request_text", [
    "open grocery list.txt", "open grocery-list.txt", "open list.txt.bak", "open mylist.txt",
])
def test_part_of_a_longer_name_is_not_a_full_name(root, request_text):
    make(root, "b/grocery list.txt", "c/grocery list.txt", "d/grocery-list.txt",
         "e/grocery-list.txt", "a/list.txt")
    wide = replace(DEFAULT_RETRIEVAL, tie_margin=1.0)
    assert retrieve(root, request_text, config=wide).tied != ()


def test_several_full_names_are_all_first(root):
    make(root, "a_v1.txt", "b_v1.txt", "c_v1.txt")
    result = retrieve(root, "compare c_v1.txt with b_v1.txt")
    assert names(root, result) == ["b_v1.txt", "c_v1.txt", "a_v1.txt"]
    assert result.tied == ()


def test_folders_are_candidates_but_never_tied(root):
    make(root, "report 1/", "report 2/", "report 3.pdf", "report 4.pdf")
    result = retrieve(root, "open the report")
    assert {c.path.name for c in result.candidates if c.is_dir} == {"report 1", "report 2"}
    assert tied(root, result) == ["report 3.pdf", "report 4.pdf"]


def test_one_file_is_not_a_tie(root):
    make(root, "report 1/", "report 2.pdf")
    assert retrieve(root, "open the report").tied == ()


def test_a_better_folder_does_not_hide_a_tie(root):
    make(root, "report/", "docs/report_v2.pdf", "docs/report_v3.pdf")
    result = retrieve(root, "open the report")
    assert names(root, result)[0] == "report"
    assert tied(root, result) == ["docs/report_v2.pdf", "docs/report_v3.pdf"]


def test_tie_margin_is_relative_to_the_best_score(root):
    make(root, "report.pdf", "report summary draft.pdf")
    best, second = retrieve(root, "report").candidates
    gap = 1 - second.score / best.score
    assert 0.1 < gap < 0.9
    for margin, count in ((gap - 0.001, 0), (gap + 0.001, 2)):
        config = replace(DEFAULT_RETRIEVAL, tie_margin=margin)
        assert len(retrieve(root, "report", config=config).tied) == count


# find_files through the registry


def find(root, query, **args):
    config = Config.from_env({"ASSISTANT_ROOTS": str(root)})
    result = build_registry(config).get("find_files")[1](query=query, **args)
    assert result.ok
    return [path.relative_to(root).as_posix() for path in result.paths]


def test_find_files_puts_the_best_match_first(root):
    make(root, "a/notes and other things.txt", "b/notes.txt")
    assert find(root, "notes") == ["b/notes.txt", "a/notes and other things.txt"]


def test_find_files_accepts_a_typo(root):
    make(root, "grocery list.txt", "report.pdf")
    assert find(root, "grocry list") == ["grocery list.txt"]


def test_find_files_returns_partial_matches_only_without_a_full_match(root):
    make(root, "report_april.md", "report_may.md", "april.md")
    assert find(root, "april report") == ["report_april.md"]
    assert find(root, "june report") == ["report_april.md", "report_may.md"]


def test_find_files_ranks_by_recency_but_does_not_match_on_it(root):
    make(root, "report_a1.pdf", age_days=900)
    make(root, "report_b1.pdf", age_days=0)
    make(root, "invoice.pdf", age_days=0)
    assert find(root, "latest report") == ["report_b1.pdf", "report_a1.pdf"]
    assert find(root, "latest tax return") == []


def test_find_files_by_type(root):
    make(root, "notes.md", "notes.txt")
    assert find(root, "markdown notes") == ["notes.md"]


def test_words_just_below_the_similarity_limit_do_not_match(root):
    make(root, "budget.txt", "planner.txt")
    assert names(root, retrieve(root, "planet")) == []  # Similarity 0.36 to "planner".
    assert find(root, "planet") == []
    assert names(root, retrieve(root, "budgie")) == ["budget.txt"]  # Similarity 0.4.


def test_find_files_keeps_full_matches_with_a_low_score(root):
    low = "work/projects/2024/client acme/final version drafts/x.txt"
    make(root, "work/a.txt", low, "b.txt", "c.txt", "d.txt")
    assert low not in names(root, retrieve(root, "work", k=10))  # Below min_score.
    assert find(root, "work") == ["work/a.txt", low]
    # A typo in a folder name matches too, although only typos in file names add to the score.
    assert find(root, "projcts") == [low]


def test_find_files_leaves_out_partial_matches_with_a_low_score(root):
    low = "work/projects/2024/client acme/final version drafts/x.txt"
    make(root, "work/a.txt", low, "b.txt", "c.txt", "d.txt")
    assert find(root, "work invoice") == ["work/a.txt"]


def test_find_files_with_a_query_without_words(root):
    make(root, "a.txt", "---")
    assert find(root, "!!") == []
    assert find(root, "---") == ["---"]


# Names in a request


@pytest.mark.parametrize(("request_text", "phrase", "expected"), [
    ("open My  RESUME now", "my resume", True), ("my resume", " my\tresume ", True),
    ("open my resumes", "my resume", False), ("open my resume_full", "my resume", False),
    ("open my resume.pdf", "my resume", False), ("is this my resume?", "my resume", True),
    ("open the resume", "my resume", False), ("tummy resume", "my resume", False),
])
def test_mentions(request_text, phrase, expected):
    assert mentions(request_text, phrase) is expected


@pytest.mark.parametrize(("request_text", "expected"), [
    ("open the plan", []),
    ("open plan.pdf", ["/h/w/plan.pdf", "/h/w/old/plan.pdf", "/h/x/w/plan.pdf"]),
    ("open old/plan.pdf", ["/h/w/old/plan.pdf"]),
    ("open OLD/Plan.pdf, please", ["/h/w/old/plan.pdf"]),
    ("open w/plan.pdf", ["/h/w/plan.pdf", "/h/x/w/plan.pdf"]),
    ("open /h/w/plan.pdf.", ["/h/w/plan.pdf"]),
    ("open x/w/plan.pdf", ["/h/x/w/plan.pdf"]),
    ("open x/w/plan.pdf and old/plan.pdf", ["/h/w/old/plan.pdf", "/h/x/w/plan.pdf"]),
    ("open my plan.pdf", ["/h/my plan.pdf"]),
])
def test_named_paths(request_text, expected):
    names = ("/h/w/plan.pdf", "/h/w/old/plan.pdf", "/h/x/w/plan.pdf", "/h/my plan.pdf")
    assert named_paths(request_text, map(Path, names)) == set(map(Path, expected))
