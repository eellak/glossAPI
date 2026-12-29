import pytest

from glossapi._naming import canonical_stem


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("report.pdf", "report"),
        ("report.json.pdf", "report.json"),
        ("article.html.pdf", "article.html"),
        ("notes.md.pdf", "notes.md"),
        ("paper.docling.json.zst", "paper"),
        ("paper.docling.json", "paper"),
        ("paper.per_page.metrics.json", "paper"),
        ("paper.latex_map.jsonl", "paper"),
        ("paper__p0001-0010.md", "paper"),
    ],
)
def test_canonical_stem_strips_one_known_suffix(filename, expected):
    assert canonical_stem(filename) == expected
