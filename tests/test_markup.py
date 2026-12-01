"""Safe Markdown rendering for the answer card."""

from frontend.markup import grounding_badge, render_answer_html


def test_html_in_answers_is_escaped():
    html = render_answer_html('Use <script>alert("x")</script> & <b>bold</b>')
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "&amp;" in html and "<b>" not in html


def test_bold_italic_and_code():
    html = render_answer_html("**Hybrid** retrieval uses *BM25* and `RRF`.")
    assert "<strong>Hybrid</strong>" in html
    assert "<em>BM25</em>" in html
    assert "<code>RRF</code>" in html


def test_bullets_become_a_list():
    html = render_answer_html("Intro line.\n* first point [1]\n* second point [2]\n\nOutro.")
    assert "<ul><li>first point [1]</li><li>second point [2]</li></ul>" in html
    assert html.startswith("<p>Intro line.</p>") and html.endswith("<p>Outro.</p>")


def test_bullets_glued_to_a_sentence_are_split():
    # Seen live: the model emitted "... BM25 [1]. * Combines ... [1]. * Overcomes ..."
    html = render_answer_html("A method like BM25 [1]. * Combines both [1]. * Overcomes gaps [1].")
    assert "<li>Combines both [1].</li>" in html and "<li>Overcomes gaps [1].</li>" in html


def test_numbered_list_and_heading():
    html = render_answer_html("## Key points\n1. One\n2. Two")
    assert "<strong>Key points</strong></p>" in html
    assert "<ol><li>One</li><li>Two</li></ol>" in html


def test_multiplication_asterisks_are_not_italics():
    html = render_answer_html("score = 2 * 3 * 4")
    assert "<em>" not in html


def test_badge_reports_mode_aware_verdict_not_raw_overlap():
    assert grounding_badge(True) == ("GROUNDED IN SOURCES", "")
    assert grounding_badge(False)[1] == " low"


def test_bold_heading_glued_to_a_sentence_gets_its_own_line():
    # Seen live: "... keyword search [1]. **Mechanism**\nBecause dense ..."
    html = render_answer_html("Combines dense and sparse search [1]. **Mechanism**\nBecause scores differ [1].")
    assert "<p>Combines dense and sparse search [1].</p>" in html
    assert "<p class='answer-heading'><strong>Mechanism</strong></p>" in html
    assert "<p>Because scores differ [1].</p>" in html


def test_bold_heading_glued_on_both_sides_is_split():
    # Seen live: "... systems [1]. **Advantages over Dense Search Alone** Hybrid retrieval is ..."
    html = render_answer_html("Both systems agree [1]. **Advantages over Dense** Hybrid retrieval wins [1].")
    assert "<p class='answer-heading'><strong>Advantages over Dense</strong></p>" in html
    assert "<p>Hybrid retrieval wins [1].</p>" in html


def test_inline_emphasis_is_left_alone():
    html = render_answer_html("This is **very** important for recall.")
    assert html == "<p>This is <strong>very</strong> important for recall.</p>"


def test_title_opening_the_answer_is_a_heading():
    html = render_answer_html("**Definition of Hybrid Retrieval** Hybrid retrieval combines both [1].")
    assert html.startswith("<p class='answer-heading'><strong>Definition of Hybrid Retrieval</strong></p>")


def test_hash_heading_glued_mid_paragraph_is_split():
    html = render_answer_html("Agreement is rewarded [1]. ### Mechanism\nDense retrieval maps text [1].")
    assert "<p class='answer-heading'><strong>Mechanism</strong></p>" in html
