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


def test_spelled_out_numbers_become_digits():
    assert t.spelled_numbers("It takes about ninety seconds") == {"90"}
    assert t.spelled_numbers("thirty-four and forty three") == {"34", "43"}
    assert t.spelled_numbers("three hundred and thirty metres") == {"330"}
    assert t.spelled_numbers("one million two hundred thousand") == {"1200000"}
    assert t.spelled_numbers("zero calories, six lanes, a hundred people") == {"0", "6", "100"}


def test_a_lone_one_is_a_pronoun_not_a_number_but_one_hundred_is():
    assert t.spelled_numbers("the one who knew, one by one") == set()
    assert t.spelled_numbers("one hundred") == {"100"}


def test_separate_number_words_do_not_merge_into_one_number():
    assert t.spelled_numbers("two three") == {"2", "3"}
    assert t.spelled_numbers("twenty twenty four") == {"20", "24"}


def test_comparable_numbers_put_digits_percent_and_words_in_one_form():
    assert t.comparable_numbers("revenue up 34% to $4,200") == {"34", "4200"}
    assert t.comparable_numbers("up thirty-four percent") == {"34"}
    assert t.comparable_numbers("at 3:45") == {"3:45"}
