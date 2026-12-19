"""ancestors field (places.py, schema, BM25 rows, assemble) and place-aware ranking in the searcher."""
from __future__ import annotations

import numpy as np

from article_db import assemble, bm25, places
from article_db.schema import TEXT_DIM, clean_row, snapshot_schema
from article_db.search import ArticleSearcher, SearchFilters

from .test_article_db import inputs, snapshot_rows  # noqa: F401 — fixture
from .test_search import ROWS, FakeClient, FakeSiglip, FakeText, img

PAGES = [
    {"title": "Ishigaki", "is_part_of": "Yaeyama Islands"},
    {"title": "Yaeyama Islands", "is_part_of": "Okinawa"},
    {"title": "Okinawa", "is_part_of": "Japan"},
    {"title": "Japan", "is_part_of": "East Asia"},  # East Asia has no page
]


# ---------------------------------------------------------------- places.py
def test_ancestors_follow_is_part_of_nearest_first():
    parents = places.parent_map(PAGES)
    assert places.ancestors("Ishigaki", "Yaeyama Islands", parents) == [
        "Yaeyama Islands", "Okinawa", "Japan", "East Asia"]  # stops at the parent without a page
    assert places.ancestors("Japan", "East Asia", parents) == ["East Asia"]
    assert places.ancestors("Nowhere", "", parents) == []


def test_ancestors_use_page_spelling_and_mediawiki_title_rules():
    parents = places.parent_map(PAGES)
    assert places.ancestors("Ishigaki", "yaeyama_Islands", parents) == [
        "Yaeyama Islands", "Okinawa", "Japan", "East Asia"]
    assert places.title_key("  kyoto__(prefecture) ") == "Kyoto (prefecture)"


def test_ancestors_stop_at_cycles_and_max_depth():
    loop = places.parent_map([{"title": "A", "is_part_of": "B"}, {"title": "B", "is_part_of": "A"}])
    assert places.ancestors("A", "B", loop) == ["B"]
    assert places.ancestors("Self", "Self", {}) == []
    chain = places.parent_map([{"title": f"P{i}", "is_part_of": f"P{i + 1}"} for i in range(40)])
    assert len(places.ancestors("P0", "P1", chain)) == places.MAX_DEPTH


# ---------------------------------------------------------------- schema / BM25 rows / assemble
def test_clean_row_ancestors_default_truncation_and_capacity():
    v = np.zeros(TEXT_DIM, np.float32)
    assert clean_row({"page_id": 1, "article_embedding": v})["ancestors"] == []
    cut: list[str] = []
    row = clean_row({"page_id": 1, "article_embedding": v, "ancestors": ["x" * 600] + [f"p{i}" for i in range(20)]},
                    truncated=cut)
    assert len(row["ancestors"]) == 16 and len(row["ancestors"][0]) == 512 and cut == ["article.ancestors"]
    assert str(snapshot_schema().field("ancestors").type) == "list<item: string>"


def test_bm25_rows_carry_ancestors():
    art = {"page_id": 7, "content_hash": "c", "title": "Ishigaki", "page_type": "city", "is_part_of": "Yaeyama Islands",
           "ancestors": ["Yaeyama Islands", "Okinawa"], "chunks": [{"chunk_index": 0, "top_section": "See", "text": "t"}]}
    assert bm25.chunk_rows(art)[0]["ancestors"] == ["Yaeyama Islands", "Okinawa"]
    assert bm25.chunk_rows({**art, "ancestors": None})[0]["ancestors"] == []


def test_assemble_writes_ancestors(inputs):  # noqa: F811
    cfg, _ = inputs
    stats = assemble.run(cfg, run_id="r1")
    rows = snapshot_rows(cfg, "r1")
    assert rows[1]["ancestors"] == ["Region"]  # the fixture pages are part of "Region", which has no page
    assert stats["articles_with_ancestors"] == 3


# ---------------------------------------------------------------- place-aware ranking
# Article 3 is "in the place" here and gets one passage.
PLACE_ROWS = {**ROWS, 3: {**ROWS[3], "chunks": [{"chunk_index": 0, "section_path": "Eat", "url": "u3",
                                                 "text": "Cologne\nramen"}]}}


class PlaceClient(FakeClient):
    """Hits depend on whether the search is limited to the place (filter contains array_contains)."""

    def __init__(self, hits, place_hits):
        super().__init__(hits)
        self.place_hits = place_hits

    def query(self, **kw):
        self.queries.append(kw)
        ids = eval(kw["filter"].split(" in ", 1)[1])  # noqa: S307 — test-only, our own string
        return [PLACE_ROWS[i] for i in ids if i in PLACE_ROWS]

    def search(self, **kw):
        if "array_contains(ancestors" in (kw.get("filter") or ""):
            self.searches.append(kw)
            return [[{"page_id": p, "offset": o, "distance": d, "entity": {"page_id": p}}
                     for p, o, d in self.place_hits.get(kw["anns_field"], [])]]
        return super().search(**kw)


GLOBAL = {"chunks[embedding]": [(1, 0, 0.9), (2, 0, 0.8), (1, 1, 0.7)],
          "images[embedding]": [(1, 2, 0.3)]}
IN_PLACE = {"chunks[embedding]": [(3, 0, 0.4)], "images[embedding]": [(3, 0, 0.2)]}


def make(place_hits=IN_PLACE):
    client = PlaceClient(GLOBAL, place_hits)
    return ArticleSearcher(client, "coll", text_embedder=FakeText(), image_embedder=FakeSiglip()), client


def test_place_expr_selects_the_place_and_everything_inside():
    assert SearchFilters.place_expr('Kyoto "x"') == '(title == "Kyoto \\"x\\"" || array_contains(ancestors, "Kyoto \\"x\\""))'


def test_place_ranks_its_articles_first_and_keeps_others():
    s, client = make()
    res = s.search("cheap ramen", place="Kyoto")
    # Article 3 (in Kyoto) only matches weakly (0.4) but is ranked first; the others still follow.
    assert [a.page_id for a in res.articles] == [3, 1, 2]
    assert res.place == "Kyoto" and res.place_articles == 1
    assert res.articles[0].chunks[0].offset == 0 and res.articles[0].chunks[0].score == 0.4
    filters = [(c["anns_field"], c["filter"]) for c in client.searches]
    assert filters == [("chunks[embedding]", ""),
                       ("chunks[embedding]", SearchFilters.place_expr("Kyoto")),
                       ("images[embedding]", SearchFilters.place_expr("Kyoto"))]
    assert s.text_embedder.calls == [["cheap ramen"]]  # one query embedding for both text searches
    assert [g.page_id for g in res.images] == [3]       # gallery = photos of the place
    assert res.to_dict()["query"]["place"] == "Kyoto"


def test_place_without_articles_changes_nothing():
    s, client = make(place_hits={})
    res = s.search("cheap ramen", place="Atlantis")
    base, _ = make(place_hits={})
    assert [a.page_id for a in res.articles] == [a.page_id for a in base.search("cheap ramen").articles]
    assert res.place_articles == 0
    # No photo in the place: the gallery falls back to every article.
    assert [c["filter"] for c in client.searches if c["anns_field"] == "images[embedding]"] == [
        SearchFilters.place_expr("Atlantis"), ""]
    assert [g.page_id for g in res.images] == [1]


def test_place_is_combined_with_filters():
    s, client = make()
    s.search("x", place="Kyoto", filters=SearchFilters(page_type="city"))
    place_search = client.searches[1]
    assert place_search["filter"] == 'page_type == "city" && ' + SearchFilters.place_expr("Kyoto")


def test_place_is_ignored_when_the_photo_picks_the_articles():
    s, client = make()
    res = s.search("where to stay", img(), place="Kyoto")
    assert res.ranking == "photo" and res.place_articles == 0
    assert not any("array_contains" in (c["filter"] or "") for c in client.searches)


def test_place_falls_back_to_is_part_of_without_ancestors_field():
    assert SearchFilters.place_expr("Kyoto", ancestors=False) == '(title == "Kyoto" || is_part_of == "Kyoto")'
    client = PlaceClient(GLOBAL, IN_PLACE)
    s = ArticleSearcher(client, "coll", text_embedder=FakeText(), image_embedder=FakeSiglip(), ancestors=False)
    res = s.search("x", place="Kyoto", mode="text")
    assert client.searches[1]["filter"] == SearchFilters.place_expr("Kyoto", ancestors=False)
    assert "ancestors" not in client.queries[0]["output_fields"] and res.articles[0].ancestors == []


def test_place_weight_is_configurable():
    client = PlaceClient(GLOBAL, IN_PLACE)
    s = ArticleSearcher(client, "coll", text_embedder=FakeText(), image_embedder=FakeSiglip(), w_place=0.0)
    assert [a.page_id for a in s.search("cheap ramen", place="Kyoto", mode="text").articles][0] == 1
