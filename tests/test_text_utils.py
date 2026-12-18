from app.backend.rag import text as t


def test_tokenize_drops_stopwords_and_stems_plurals():
    assert t.tokenize("Show me the red cars passing") == ["red", "car", "pass"]
    assert t.tokenize("batteries", do_stem=True) == ["battery"]


def test_normalize_for_match_ignores_case_and_punctuation():
    assert t.normalize_for_match("Revenue grew, 34%!  ") == "revenue grew 34"


def test_quote_coverage_exact_partial_and_fabricated():
    evidence = "Revenue grew thirty four percent year over year and margins improved"
    # Hyphenation / case / punctuation differences must not break a verbatim match.
    assert t.quote_coverage("revenue grew thirty-four percent", evidence) == 1.0
    assert t.quote_coverage("Revenue grew thirty four percent", evidence) == 1.0
    # A partly invented quote only gets credit for its longest genuine run.
    assert t.quote_coverage("revenue grew thirty four percent and profits tripled", evidence) < 0.75
    assert t.quote_coverage("margins collapsed by half", evidence) < 0.5
    assert t.quote_coverage("", evidence) == 0.0


def test_split_sentences_and_long_chunking():
    parts = t.split_sentences("First one. Second one! Third one?")
    assert parts == ["First one.", "Second one!", "Third one?"]
    chunks = t.split_sentences("word " * 100, max_words=40)
    assert len(chunks) == 3 and all(len(c.split()) <= 40 for c in chunks)


def test_numbers_in_canonicalises_commas_and_percent():
    assert t.numbers_in("grew 34% to $4,200 at 3:45.") == {"34%", "4200", "3:45"}


def test_format_timestamp():
    assert t.format_timestamp(65) == "1:05"
    assert t.format_timestamp(3725) == "1:02:05"


def test_bm25_ranks_matching_documents_first_and_ignores_repeated_query_terms():
    docs = [
        t.tokenize("pizza dough flour yeast"),
        t.tokenize("rocket launch pad countdown"),
        t.tokenize("pizza oven temperature degrees"),
    ]
    bm25 = t.BM25(docs)
    scores = bm25.scores(t.tokenize("pizza oven temperature"))
    assert scores[2] > scores[0] > scores[1] == 0.0
    assert bm25.scores(["pizza", "pizza", "pizza"]) == bm25.scores(["pizza"])


def test_bm25_handles_empty_pool():
    assert t.BM25([]).scores(["x"]) == []


def test_index_text_combines_title_transcript_and_ocr():
    assert t.index_text({"title": "T", "text_context": "spoken", "ocr_text": "on screen"}) == "T . spoken . on screen"
    assert t.index_text({}) == ""
