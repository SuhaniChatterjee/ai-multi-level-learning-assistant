"""Design tokens and stylesheet — "Aether" dark theme.

Ported from the Stitch design export (`stitch_neural_knowledge_odyssey`). The
palette is the Material 3 dark scheme that export defines; typography is
Space Grotesk for headings and Inter for body text, matching the source.

Streamlit renders its own DOM and only accepts injected CSS, so every rule here
targets a Streamlit ``data-testid`` or generated class. Those are the documented
styling hooks and the reason the selectors look the way they do. Structural
parts of the design that Streamlit cannot express — the left icon rail, the
top nav bar, the free-floating node graph — are deliberately not attempted;
see docs/DEPLOYMENT.md for the fidelity trade-off that was agreed.

To restyle, edit :data:`TOKENS`.
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------- #
# Design tokens (from the Stitch export's tailwind theme)
# --------------------------------------------------------------------------- #
TOKENS: dict[str, Any] = {
    # -- typography ----------------------------------------------------- #
    "font": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    "font_display": "'Space Grotesk', 'Inter', sans-serif",
    "font_mono": "'JetBrains Mono', 'SF Mono', Menlo, monospace",

    # -- core palette --------------------------------------------------- #
    "primary": "#4cd7f6",            # cyan accent
    "primary_dim": "#06b6d4",
    "primary_soft": "rgba(76, 215, 246, 0.12)",
    "secondary": "#d3bbff",          # lavender
    "secondary_deep": "#6d28d9",
    "tertiary": "#ffb0cd",           # pink

    # -- surfaces ------------------------------------------------------- #
    "bg": "#0d1321",
    "surface": "#1a1f2e",
    "surface_high": "#2f3444",
    "surface_bright": "#333949",

    # -- text ----------------------------------------------------------- #
    "text": "#dde2f6",
    "text_muted": "#869397",
    "text_faint": "#5f6b70",

    # -- semantic ------------------------------------------------------- #
    "error": "#ffb4ab",
    "success": "#4cd7f6",

    # -- effects -------------------------------------------------------- #
    "glow": "0 0 20px rgba(76, 215, 246, 0.25)",
    "glow_strong": "0 0 32px rgba(76, 215, 246, 0.40)",
    "border": "rgba(134, 147, 151, 0.22)",
    "border_bright": "rgba(76, 215, 246, 0.45)",
    "shadow": "0 4px 24px rgba(0, 0, 0, 0.45)",

    # -- shape ---------------------------------------------------------- #
    "radius": "16px",
    "radius_sm": "10px",
    "radius_pill": "999px",
    "content_max_width": "900px",
}


def stylesheet(tokens: dict[str, Any] | None = None) -> str:
    """Return the ``<style>`` block for the app, interpolating design tokens."""
    t = {**TOKENS, **(tokens or {})}
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

/* ---------- base ---------- */
.stApp {{ background: {t['bg']}; }}
html, body, [class*="css"], p, li, span, div {{
    font-family: {t['font']}; color: {t['text']};
}}
h1, h2, h3, h4, .hero-title {{ font-family: {t['font_display']}; letter-spacing: -0.02em; }}
.block-container {{ max-width: {t['content_max_width']}; padding-top: 2rem; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- header ---------- */
.hero-wrap {{ display: flex; align-items: center; gap: 0.85rem; margin-bottom: 0.15rem; }}
.hero-mark {{
    width: 38px; height: 38px; border-radius: 50%; flex: 0 0 38px;
    display: grid; place-items: center; font-size: 1.05rem;
    background: radial-gradient(circle at 30% 30%, {t['primary']}, {t['primary_dim']});
    box-shadow: {t['glow_strong']};
}}
.hero-title {{
    font-size: 2.1rem; font-weight: 700; color: {t['text']}; line-height: 1.1;
}}
.hero-title .accent {{ color: {t['primary']}; }}
.hero-sub {{ color: {t['text_muted']}; font-size: 0.94rem; margin: 0.35rem 0 1.5rem 0; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{
    background: {t['surface']};
    border-right: 1px solid {t['border']};
}}
[data-testid="stSidebar"] h3 {{
    font-family: {t['font_display']}; font-size: 0.74rem; font-weight: 700;
    letter-spacing: 0.14em; text-transform: uppercase; color: {t['primary']};
}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] small {{ color: {t['text_muted']}; }}

/* ---------- badges ---------- */
.badge {{
    display: inline-block; padding: 3px 10px; border-radius: {t['radius_pill']};
    font-size: 0.7rem; font-weight: 600; margin: 0 5px 4px 0;
    font-family: {t['font_mono']}; letter-spacing: 0.03em;
    border: 1px solid {t['border']};
}}
.badge-ok    {{ background: {t['primary_soft']}; color: {t['primary']};
                border-color: {t['border_bright']}; }}
.badge-warn  {{ background: rgba(255, 176, 205, 0.12); color: {t['tertiary']}; }}
.badge-info  {{ background: rgba(211, 187, 255, 0.12); color: {t['secondary']}; }}
.badge-muted {{ background: {t['surface_high']}; color: {t['text_muted']}; }}

/* ---------- synthesized answer card ---------- */
.insight-card {{
    position: relative; margin: 0.4rem 0 1rem 0; padding: 1.25rem 1.4rem;
    background: linear-gradient(160deg, {t['surface']} 0%, #16141f 100%);
    border: 1px solid {t['border']}; border-radius: {t['radius']};
    box-shadow: {t['shadow']};
}}
.insight-card::before {{
    content: ""; position: absolute; inset: -1px; border-radius: {t['radius']};
    padding: 1px; pointer-events: none;
    background: linear-gradient(135deg, {t['primary']}, transparent 45%,
                                transparent 60%, {t['secondary_deep']});
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor; mask-composite: exclude;
    opacity: 0.55;
}}
.insight-head {{ display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.9rem; }}
.insight-icon {{
    width: 34px; height: 34px; border-radius: {t['radius_sm']}; flex: 0 0 34px;
    display: grid; place-items: center; font-size: 1rem;
    background: {t['primary_soft']}; border: 1px solid {t['border_bright']};
}}
.insight-title {{
    font-family: {t['font_display']}; font-size: 1.12rem; font-weight: 600;
    color: {t['text']}; line-height: 1.2;
}}
.insight-meta {{ font-size: 0.76rem; color: {t['text_muted']}; }}
.insight-body {{ font-size: 0.95rem; line-height: 1.72; color: {t['text']}; }}
.insight-body em {{ color: {t['secondary']}; font-style: italic; }}

/* confidence pill, floated top-right of the card */
.conf-pill {{
    position: absolute; top: -12px; right: 16px;
    padding: 4px 13px; border-radius: {t['radius_pill']};
    font-size: 0.72rem; font-weight: 700; font-family: {t['font_mono']};
    background: {t['primary']}; color: #04222b;
    box-shadow: {t['glow']};
}}
.conf-pill.low {{ background: {t['tertiary']}; color: #3e0022; }}

/* ---------- retrieved chunk cards ---------- */
.chunk-card {{
    position: relative; margin-bottom: 0.7rem; padding: 0.85rem 1rem;
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: {t['radius_sm']};
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}}
.chunk-card:hover {{ border-color: {t['border_bright']}; box-shadow: {t['glow']}; }}
.chunk-card.cited {{ border-left: 2px solid {t['primary']}; }}
.chunk-head {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 0.6rem; margin-bottom: 0.45rem;
}}
.chunk-id {{
    font-family: {t['font_mono']}; font-size: 0.72rem; font-weight: 600;
    color: {t['primary']}; letter-spacing: 0.06em; text-transform: uppercase;
}}
.chunk-score {{
    font-family: {t['font_mono']}; font-size: 0.74rem; font-weight: 700;
    padding: 2px 9px; border-radius: {t['radius_pill']};
    background: {t['primary_soft']}; color: {t['primary']};
    border: 1px solid {t['border_bright']};
}}
.chunk-text {{ font-size: 0.85rem; line-height: 1.6; color: {t['text']}; opacity: 0.92; }}
.chunk-meta {{
    font-family: {t['font_mono']}; font-size: 0.68rem;
    color: {t['text_muted']}; margin-top: 0.5rem;
}}
/* score bar, as in the design's document cards */
.score-bar {{
    height: 3px; border-radius: 2px; background: {t['surface_high']};
    margin-top: 0.55rem; overflow: hidden;
}}
.score-bar > span {{
    display: block; height: 100%; border-radius: 2px;
    background: linear-gradient(90deg, {t['primary']}, {t['secondary']});
}}

/* ---------- citation chips ---------- */
.cite-chip {{
    display: inline-block; margin: 0 5px 5px 0; padding: 3px 10px;
    font-family: {t['font_mono']}; font-size: 0.72rem; font-weight: 600;
    background: {t['surface_high']}; color: {t['text']};
    border: 1px solid {t['border']}; border-radius: {t['radius_pill']};
}}
.cite-chip .n {{ color: {t['primary']}; }}

/* ---------- widgets ---------- */
.stButton > button {{
    border-radius: {t['radius_sm']}; font-weight: 600;
    background: {t['surface_high']}; color: {t['text']};
    border: 1px solid {t['border']}; transition: all 0.16s ease;
}}
.stButton > button:hover {{
    border-color: {t['border_bright']}; box-shadow: {t['glow']}; color: {t['primary']};
}}
.stButton > button[kind="primary"] {{
    background: {t['primary']}; border-color: {t['primary']}; color: #04222b;
}}
[data-testid="stChatInput"] {{
    background: {t['surface']}; border: 1px solid {t['border_bright']};
    border-radius: {t['radius']}; box-shadow: {t['glow']};
}}
[data-testid="stExpander"] details {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: {t['radius_sm']};
}}
[data-testid="stExpander"] summary {{ font-size: 0.86rem; color: {t['text_muted']}; }}
[data-testid="stExpander"] summary:hover {{ color: {t['primary']}; }}
[data-testid="stFileUploaderDropzone"] {{
    background: {t['surface']}; border: 1px dashed {t['border_bright']};
    border-radius: {t['radius_sm']};
}}
/* Streamlit's dropzone caption reports server.maxUploadSize, a transport limit
   that can exceed what the ingestion layer accepts. The sidebar states the
   effective limit instead, so hide the built-in line to avoid two conflicting
   numbers sitting next to each other. */
[data-testid="stFileUploaderDropzoneInstructions"] small {{ display: none; }}
[data-testid="stChatMessage"] {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: {t['radius']};
}}
code {{ color: {t['primary']}; background: {t['surface_high']}; }}
hr {{ border-color: {t['border']}; }}
</style>
"""


def confidence_pill(score: float) -> str:
    """Confidence badge markup, matching the design's floating pill."""
    low = "" if score >= 0.5 else " low"
    return f"<div class='conf-pill{low}'>{score * 100:.0f}% CONFIDENCE</div>"
