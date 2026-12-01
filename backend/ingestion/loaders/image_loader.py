"""Image loader: OCR + vision captioning for the multimodal path.

Both capabilities are *optional accelerators*:

* **OCR** needs the ``tesseract`` binary plus ``pytesseract``.
* **Captioning** needs a vision-language model (BLIP by default) to be
  downloadable or already cached.

Neither is present in the default offline environment, so this loader is built
to degrade in well-defined steps rather than fail:

    caption + OCR text  ->  OCR text only  ->  caption only  ->  metadata stub

A metadata stub still makes the image discoverable by filename and dimensions,
which is better than dropping it from the index entirely.
"""

from __future__ import annotations

import functools
from pathlib import Path

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.observability import get_logger
from backend.utils.text import clean_text
from backend.utils.types import DocumentMetadata

logger = get_logger(__name__)


@functools.lru_cache(maxsize=1)
def ocr_available() -> bool:
    """Whether pytesseract *and* the tesseract binary are usable."""
    try:
        import pytesseract  # type: ignore

        pytesseract.get_tesseract_version()
        return True
    except Exception as exc:  # noqa: BLE001 - any failure means unavailable
        logger.info("OCR unavailable (%s); images will be indexed without text.", exc)
        return False


@functools.lru_cache(maxsize=1)
def _captioner(model_name: str = "Salesforce/blip-image-captioning-base"):
    """Load a BLIP captioning pipeline, or return ``None`` if unavailable.

    Cached so a failed load is attempted only once per process.
    """
    try:
        from transformers import pipeline

        return pipeline("image-to-text", model=model_name)
    except Exception as exc:  # noqa: BLE001 - offline, missing model, etc.
        logger.info("Image captioning unavailable (%s).", type(exc).__name__)
        return None


def caption_image(image, model_name: str = "Salesforce/blip-image-captioning-base") -> str:
    """Generate a natural-language caption for a PIL image. ``""`` if unavailable."""
    pipe = _captioner(model_name)
    if pipe is None:
        return ""
    try:
        result = pipe(image)
        if isinstance(result, list) and result:
            return clean_text(str(result[0].get("generated_text", "")))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Captioning failed: %s", exc)
    return ""


def ocr_image(image, language: str = "eng") -> str:
    """Extract text from a PIL image via Tesseract. ``""`` if unavailable."""
    if not ocr_available():
        return ""
    try:
        import pytesseract  # type: ignore

        return clean_text(pytesseract.image_to_string(image, lang=language))
    except Exception as exc:  # noqa: BLE001
        logger.debug("OCR failed: %s", exc)
        return ""


class ImageLoader:
    """Indexes an image via its caption, OCR text and intrinsic metadata."""

    name = "image"
    extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")

    def __init__(self, ocr_enabled: bool = True, ocr_language: str = "eng",
                 caption_model: str = "Salesforce/blip-image-captioning-base") -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language
        self.caption_model = caption_model

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            raise LoaderError("Pillow is required to ingest images.") from exc

        try:
            with Image.open(path) as img:
                img.load()
                width, height, mode = img.width, img.height, img.mode
                rgb = img.convert("RGB")
                caption = caption_image(rgb, self.caption_model)
                ocr_text = ocr_image(rgb, self.ocr_language) if self.ocr_enabled else ""
        except LoaderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LoaderError(f"Cannot open image {path.name}: {exc}") from exc

        blocks: list[Block] = []
        heading = [path.stem]

        if caption:
            blocks.append(
                Block(text=f"Image description: {caption}", heading_path=heading,
                      content_type="image_caption",
                      extra={"model": self.caption_model})
            )
        if ocr_text and len(ocr_text) > 10:
            blocks.append(
                Block(text=f"Text in image:\n{ocr_text}", heading_path=heading,
                      content_type="text", extra={"kind": "ocr"})
            )

        if not blocks:
            # Degraded path: still index something so the file is discoverable.
            blocks.append(
                Block(
                    text=f"Image file: {path.name} ({width}x{height}, {mode}). "
                         "No caption or OCR text could be extracted.",
                    heading_path=heading,
                    content_type="image_caption",
                    extra={"degraded": True},
                )
            )
            logger.warning(
                "Indexed %s as a metadata stub (no OCR/captioning available).", path.name
            )

        text = "\n\n".join(b.text for b in blocks)
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="image",
            num_chars=len(text),
            checksum=checksum(f"{path.name}:{width}x{height}:{text}"),
            title=path.stem,
            extra={
                "width": width,
                "height": height,
                "mode": mode,
                "has_caption": bool(caption),
                "has_ocr": bool(ocr_text),
            },
        )
        return LoadResult(blocks=blocks, metadata=meta)
