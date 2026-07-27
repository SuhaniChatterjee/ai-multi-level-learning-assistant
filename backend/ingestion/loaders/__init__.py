"""Loader registry.

Maps file extensions to loader instances. Adding a new format means writing one
loader class and registering it here — nothing else in the pipeline changes.
"""

from __future__ import annotations

from pathlib import Path

from backend.ingestion.base import Loader, LoaderError
from backend.ingestion.loaders.image_loader import ImageLoader
from backend.ingestion.loaders.office_loader import DocxLoader, PptxLoader
from backend.ingestion.loaders.pdf_loader import PDFLoader
from backend.ingestion.loaders.tabular_loader import CSVLoader
from backend.ingestion.loaders.text_loader import MarkdownLoader, TextLoader
from backend.ingestion.loaders.web_loader import HTMLLoader, WebLoader

__all__ = [
    "CSVLoader",
    "DocxLoader",
    "HTMLLoader",
    "ImageLoader",
    "LoaderRegistry",
    "MarkdownLoader",
    "PDFLoader",
    "PptxLoader",
    "TextLoader",
    "WebLoader",
    "default_registry",
]


class LoaderRegistry:
    """Resolves a file path to the loader that can parse it."""

    def __init__(self, loaders: list[Loader] | None = None) -> None:
        self._loaders: list[Loader] = list(loaders or [])

    def register(self, loader: Loader) -> None:
        """Add a loader. Later registrations take precedence."""
        self._loaders.insert(0, loader)

    def for_path(self, path: Path) -> Loader:
        """Return the loader for ``path`` or raise :class:`LoaderError`."""
        for loader in self._loaders:
            if loader.can_handle(path):
                return loader
        raise LoaderError(
            f"No loader registered for '{path.suffix or path.name}'. "
            f"Supported: {', '.join(sorted(self.supported_extensions()))}"
        )

    def supported_extensions(self) -> set[str]:
        """Every extension any registered loader claims."""
        return {ext for loader in self._loaders for ext in loader.extensions}


def default_registry(ocr_enabled: bool = True, ocr_language: str = "eng") -> LoaderRegistry:
    """Registry covering every format the system supports."""
    return LoaderRegistry(
        [
            PDFLoader(),
            MarkdownLoader(),
            TextLoader(),
            HTMLLoader(),
            DocxLoader(),
            PptxLoader(),
            CSVLoader(),
            ImageLoader(ocr_enabled=ocr_enabled, ocr_language=ocr_language),
        ]
    )
