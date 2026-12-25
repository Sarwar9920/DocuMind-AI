from pathlib import Path
import threading
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR

from app.models import PageExtraction


_ocr_lock = threading.Lock()
_ocr_instance: RapidOCR | None = None


def get_ocr_engine() -> RapidOCR:
    """Lazy-initialize a shared RapidOCR engine instance."""
    global _ocr_instance
    if _ocr_instance is None:
        with _ocr_lock:
            if _ocr_instance is None:
                _ocr_instance = RapidOCR()
    return _ocr_instance


def _run_ocr_on_page(page: pymupdf.Page, dpi: int) -> str:
    """Render a PDF page to an RGB image and extract text using RapidOCR."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    img_array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    engine = get_ocr_engine()
    result, _ = engine(img_array)
    if not result:
        return ""

    # RapidOCR returns a list of [box, text, confidence]
    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
    return "\n".join(lines)


def extract_pdf_pages(
    pdf_path: Path,
    min_native_chars_per_page: int = 40,
    ocr_render_dpi: int = 200,
) -> tuple[list[PageExtraction], int, int]:
    """
    Extract text from each page of a PDF using native text first,
    falling back to OCR for scanned or image-heavy pages.

    Returns:
        (pages, native_page_count, ocr_page_count)
    """
    pages: list[PageExtraction] = []
    native_count = 0
    ocr_count = 0

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            native_text = page.get_text("text").strip()

            if len(native_text) >= min_native_chars_per_page:
                pages.append(
                    PageExtraction(
                        page_number=idx,
                        method="native",
                        char_count=len(native_text),
                        text=native_text,
                    )
                )
                native_count += 1
                continue

            ocr_text = _run_ocr_on_page(page, dpi=ocr_render_dpi).strip()
            if len(ocr_text) >= len(native_text):
                chosen_text = ocr_text
                method = "ocr"
                ocr_count += 1
            else:
                chosen_text = native_text
                method = "native"
                native_count += 1

            pages.append(
                PageExtraction(
                    page_number=idx,
                    method=method,
                    char_count=len(chosen_text),
                    text=chosen_text,
                )
            )

    return pages, native_count, ocr_count
