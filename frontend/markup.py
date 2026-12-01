"""Safe rendering of LLM answers inside the custom HTML answer card.

The answer card is raw HTML (``st.markdown(..., unsafe_allow_html=True)``), so
model output must be escaped first: it can echo text from uploaded documents,
and that text must never become live markup. After escaping, the small subset
of Markdown that chat models actually emit is converted:

* ``**bold**`` and ``__bold__``  -> ``<strong>``
* ``*italic*``                    -> ``<em>``
* ```code```                      -> ``<code>``
* ``# Heading`` lines              -> bold paragraph
* ``* item`` / ``- item`` lines    -> ``<ul><li>``
* ``1. item`` lines                -> ``<ol><li>``
* blank line                       -> paragraph break

Pure functions, no Streamlit import, so they are unit-tested directly.
"""

from __future__ import annotations

import re

_BULLET = re.compile(r"^\s*[*\-•]\s+(.*)$")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_HEADING = re.compile(r"^\s*#{1,6}\s+(.*)$")


def escape_html(text: str) -> str:
    """Escape text so it cannot inject markup."""
    return (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))


def _inline(text: str) -> str:
    """Inline Markdown on already-escaped text."""
    text = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"__(?=\S)(.+?)(?<=\S)__", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![*\w])\*(?=[^\s*])([^*\n]+?)(?<=\S)\*(?![*\w])", r"<em>\1</em>", text)
    return text


def render_answer_html(answer: str) -> str:
    """Escaped, lightly formatted HTML for a model answer."""
    blocks: list[str] = []
    list_tag: str | None = None
    items: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append("<p>" + "<br/>".join(paragraph) + "</p>")
            paragraph.clear()

    def flush_list() -> None:
        nonlocal list_tag
        if list_tag:
            blocks.append(f"<{list_tag}>" + "".join(f"<li>{i}</li>" for i in items)
                          + f"</{list_tag}>")
            items.clear()
            list_tag = None

    # Models sometimes glue a list onto the end of a sentence ("... [1]. * Next")
    # instead of starting a new line; split those back into lines.
    normalised = re.sub(r"(?<=[.:\]])\s+(?=\*\s|\-\s(?=[A-Z]))", "\n", answer.strip())
    # Likewise a bold heading glued to the previous sentence ("... [1]. **Mechanism**\n").
    normalised = re.sub(r"(?<=[.:\]])[ \t]+(?=\*\*[^*\n]+\*\*[ \t]*(?:\n|$))", "\n", normalised)
    # ...or glued on both sides: "... [1]. **Advantages** Hybrid retrieval is ...".
    # A short bold phrase between the end of one sentence and the capitalised
    # start of the next is a section heading, not inline emphasis.
    normalised = re.sub(r"(?<=[.:\]])[ \t]+(\*\*[^*\n]{2,80}\*\*):?[ \t]+(?=[A-Z])", "\n\\1\n", normalised)
    # ...including a title that opens the answer ("**Definition** Hybrid ...").
    normalised = re.sub(r"^(\*\*[^*\n]{2,80}\*\*):?[ \t]+(?=[A-Z])", "\\1\n", normalised)
    # "#" headings glued mid-paragraph ("... [1]. ### Mechanism ...").
    normalised = re.sub(r"(?<=[.:\]])[ \t]+(?=#{1,6}[ \t])", "\n", normalised)

    for raw in normalised.splitlines():
        line = escape_html(raw.rstrip())
        if not line.strip():
            flush_paragraph()
            flush_list()
            continue
        bullet, numbered, heading = _BULLET.match(line), _NUMBERED.match(line), _HEADING.match(line)
        if bullet or numbered:
            tag = "ul" if bullet else "ol"
            flush_paragraph()
            if list_tag and list_tag != tag:
                flush_list()
            list_tag = tag
            items.append(_inline((bullet or numbered).group(1)))
            continue
        flush_list()
        bold_line = re.fullmatch(r"\s*\*\*([^*]+)\*\*:?\s*", line)
        if heading or bold_line:
            flush_paragraph()
            title = (heading or bold_line).group(1)
            blocks.append(f"<p class='answer-heading'><strong>{_inline(title)}</strong></p>")
            continue
        paragraph.append(_inline(line))

    flush_paragraph()
    flush_list()
    return "".join(blocks)


def grounding_badge(grounded: bool) -> tuple[str, str]:
    """(label, css modifier) for the answer card's badge.

    The raw groundedness number is lexical word overlap, which is low *by
    design* for simplified explanations (an ELI5 answer replaces jargon with
    everyday words). Showing it as "25% CONFIDENCE" misreads as uncertainty,
    so the card shows the mode-aware verdict; the number stays in the trace.
    """
    return ("GROUNDED IN SOURCES", "") if grounded else ("CHECK THE SOURCES", " low")
