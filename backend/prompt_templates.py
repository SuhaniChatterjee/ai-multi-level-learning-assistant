"""Backwards-compatibility shim for the original prompt module.

The implementation now lives in :mod:`backend.prompts.templates`, which keeps
the original ELI5 / College / Interview modes and adds School, Research, Teacher
and Coding Mentor, plus citation enforcement and prompt-injection defence.

Existing code doing ``from backend.prompt_templates import get_prompt_template``
continues to work unchanged.
"""

from backend.prompts.templates import (  # noqa: F401
    DEFAULT_MODE,
    LEGACY_MODES,
    MODES,
    REFUSAL,
    build_messages,
    format_context,
    get_mode,
    get_prompt_template,
    list_modes,
)

__all__ = [
    "DEFAULT_MODE",
    "LEGACY_MODES",
    "MODES",
    "REFUSAL",
    "build_messages",
    "format_context",
    "get_mode",
    "get_prompt_template",
    "list_modes",
]
