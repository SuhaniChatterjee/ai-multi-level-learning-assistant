"""Document ingestion: loaders, chunking and the write-path service."""

from backend.ingestion.base import Block, Loader, LoaderError, LoadResult
from backend.ingestion.chunking import Chunker
from backend.ingestion.loaders import LoaderRegistry, default_registry
from backend.ingestion.service import IngestionResult, IngestionService

__all__ = [
    "Block",
    "Chunker",
    "IngestionResult",
    "IngestionService",
    "Loader",
    "LoaderError",
    "LoaderRegistry",
    "LoadResult",
    "default_registry",
]
