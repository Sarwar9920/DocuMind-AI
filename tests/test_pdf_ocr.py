from pathlib import Path
import io

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from app.services.pdf_ocr import extract_pdf_pages


def _create_native_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=14)
    doc.save(path)
    doc.close()


def _create_scanned_image_pdf(path: Path, text: str) -> None:
    img = Image.new("RGB", (900, 260), color="white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((40, 90), text, fill="black", font=font)

    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=900, height=260)
    page.insert_image(page.rect, stream=img_bytes.getvalue())
    doc.save(path)
    doc.close()


def test_native_pdf_extraction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "native.pdf"
    sample = (
        "FastAPI is a modern Python web framework for building APIs. "
        "LangChain orchestrates retrieval-augmented generation pipelines."
    )
    _create_native_pdf(pdf_path, sample)

    pages, native_count, ocr_count = extract_pdf_pages(pdf_path)

    assert len(pages) == 1
    assert native_count == 1
    assert ocr_count == 0
    assert pages[0].method == "native"
    assert "FastAPI" in pages[0].text
    assert "LangChain" in pages[0].text


def test_scanned_pdf_ocr_extraction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    _create_scanned_image_pdf(pdf_path, "INVOICE TOTAL 4250 USD")

    pages, native_count, ocr_count = extract_pdf_pages(pdf_path)

    assert len(pages) == 1
    assert native_count == 0
    assert ocr_count == 1
    assert pages[0].method == "ocr"
    assert "4250" in pages[0].text
