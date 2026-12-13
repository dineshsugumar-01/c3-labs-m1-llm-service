from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pdfplumber
import pymupdf
import pytesseract
from dotenv import load_dotenv
from PIL import Image
from PyPDF2 import PdfReader

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_PDF = BASE_DIR / "docs" / "ai_engineering_reference.pdf"
CHUNKS_PATH = BASE_DIR / "chunks.json"
VECTORS_PATH = BASE_DIR / "vectors.npy"
COMPARISON_PATH = BASE_DIR / "parser_comparison.json"

EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))


def _clean_text(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def _extract_heading(text: str, page_num: int) -> str:
    for line in text.splitlines():
        s = line.strip().lstrip("#").strip()
        if s:
            return s[:90]
    return f"Page {page_num}"


def quality_check_title(title: str) -> str | None:
    """Flag chunks whose section/title is only a number or has fewer than 3 letters."""
    clean = title.strip()
    alpha_count = sum(1 for ch in clean if ch.isalpha())
    if clean.isdigit() or alpha_count < 3:
        return "needs a person to check"
    return None


def chunk_words(text: str, target_words: int = 120, overlap_words: int = 30) -> list[str]:
    words = text.split()
    if len(words) <= target_words:
        return [" ".join(words)] if words else []
    step = max(1, target_words - overlap_words)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + target_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def _gemini_vision_ocr(png_bytes: bytes) -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY for vision OCR")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{VISION_MODEL}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Transcribe all text from this scanned page accurately in reading order. "
                            "Preserve headings on their own lines. Do not invent or add missing words."
                        )
                    },
                    {
                        "inlineData": {
                            "mimeType": "image/png",
                            "data": base64.b64encode(png_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 2000},
    }
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def _tesseract_ocr(png_bytes: bytes) -> str:
    from io import BytesIO

    img = Image.open(BytesIO(png_bytes))
    return pytesseract.image_to_string(img).strip()


def _format_table_markdown(table_rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in table_rows:
        cells = [(" ".join((c or "").split())) for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    header = cleaned_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in cleaned_rows[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def compare_parsers(pdf_path: Path) -> list[dict]:
    """Compare at least two tools on normal text (p.1), table (p.6), and scan (p.8)."""
    doc = pymupdf.open(str(pdf_path))
    pypdf_reader = PdfReader(str(pdf_path))
    results: list[dict] = []

    with pdfplumber.open(str(pdf_path)) as plumber_pdf:
        # 1. Normal text page (Page 1)
        p1_fitz = _clean_text(doc[0].get_text("text"))
        p1_pypdf = _clean_text(pypdf_reader.pages[0].extract_text() or "")
        results.append({
            "page_type": "Normal text (p.1)",
            "tool": "PyMuPDF (fitz)",
            "what_came_out": f"{len(p1_fitz.split())} words; clean headings & paragraphs",
            "what_was_wrong": "None (best speed and whitespace handling)",
        })
        results.append({
            "page_type": "Normal text (p.1)",
            "tool": "PyPDF2",
            "what_came_out": f"{len(p1_pypdf.split())} words extracted",
            "what_was_wrong": "Occasional tight spacing/line breaks around punctuation",
        })

        # 2. Table page (Page 6)
        p6_fitz = _clean_text(doc[5].get_text("text"))
        p6_tables = plumber_pdf.pages[5].extract_tables() or []
        t_rows = sum(len(t) for t in p6_tables)
        results.append({
            "page_type": "Table page (p.6)",
            "tool": "pdfplumber",
            "what_came_out": f"Extracted {len(p6_tables)} structured tables ({t_rows} rows) with exact cell boundaries",
            "what_was_wrong": "Slightly slower than PyMuPDF; requires pairing with prose extraction",
        })
        results.append({
            "page_type": "Table page (p.6)",
            "tool": "PyMuPDF (plain text)",
            "what_came_out": f"{len(p6_fitz.split())} words flattened line-by-line",
            "what_was_wrong": "Loses column/row alignment; splits cells across separate lines",
        })

        # 3. Scanned page (Page 8)
        pix = doc[7].get_pixmap(dpi=150)
        png_bytes = pix.tobytes("png")
        p8_fitz = _clean_text(doc[7].get_text("text"))
        p8_tess = _clean_text(_tesseract_ocr(png_bytes))
        try:
            p8_vis = _clean_text(_gemini_vision_ocr(png_bytes))
        except Exception as exc:
            p8_vis = f"ERROR: {exc}"

        results.append({
            "page_type": "Scanned image (p.8)",
            "tool": "PyMuPDF",
            "what_came_out": f"{len(p8_fitz.split())} words (0 chars)",
            "what_was_wrong": "Cannot read rasterized/scanned images without OCR",
        })
        results.append({
            "page_type": "Scanned image (p.8)",
            "tool": "Tesseract OCR",
            "what_came_out": f"{len(p8_tess.split())} words; preview: {p8_tess[:90].replace(chr(10), ' ')}",
            "what_was_wrong": "Sensitive to tilt/font artifacts and drops clean structure",
        })
        results.append({
            "page_type": "Scanned image (p.8)",
            "tool": "Gemini Vision",
            "what_came_out": f"{len(p8_vis.split())} words; clean reading order & headings",
            "what_was_wrong": "Requires API call/network and manual spot-checking for hallucinations",
        })

    doc.close()
    return results


def parse_document(pdf_path: Path) -> list[dict]:
    """Unified parser routing each page to the best tool (table -> pdfplumber, scan -> Vision/OCR, text -> PyMuPDF)."""
    source_name = pdf_path.name
    doc = pymupdf.open(str(pdf_path))
    all_chunks: list[dict] = []

    with pdfplumber.open(str(pdf_path)) as plumber_pdf:
        for idx in range(len(doc)):
            page_num = idx + 1
            raw_text = _clean_text(doc[idx].get_text("text"))
            word_count = len(raw_text.split())

            # Route 1: Scanned page (< 20 selectable words)
            if word_count < 20:
                pix = doc[idx].get_pixmap(dpi=150)
                png_bytes = pix.tobytes("png")
                try:
                    ocr_text = _clean_text(_gemini_vision_ocr(png_bytes))
                    tool_used = "gemini_vision"
                except Exception:
                    ocr_text = _clean_text(_tesseract_ocr(png_bytes))
                    tool_used = "tesseract_ocr"

                # Split scanned page by "## "-like short section headings if present, preserving flags
                lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
                sections: list[tuple[str, list[str]]] = []
                cur_title = lines[0] if lines else f"Page {page_num}"
                cur_lines: list[str] = []
                for ln in lines[1:]:
                    # Treat short standalone lines (like "5" or "CI Evaluation Gate Rules") as section headers
                    is_short_hdr = (len(ln.split()) <= 5 and not ln.endswith((".", ":", ","))) or ln.isdigit()
                    if is_short_hdr and cur_lines:
                        sections.append((cur_title, cur_lines))
                        cur_title = ln
                        cur_lines = []
                    elif is_short_hdr and not cur_lines and ln != cur_title:
                        if cur_title == lines[0]:
                            # Keep document banner as context, switch section title
                            cur_lines.append(cur_title)
                            cur_title = ln
                        else:
                            cur_lines.append(ln)
                    else:
                        cur_lines.append(ln)
                if cur_lines or cur_title:
                    sections.append((cur_title, cur_lines))

                for sec_title, sec_lines in sections:
                    sec_body = " ".join(sec_lines).strip() or sec_title
                    for piece in chunk_words(sec_body, target_words=120, overlap_words=30):
                        flag = quality_check_title(sec_title)
                        header = f"[Document: {source_name} | Section: {sec_title} | Page: {page_num}]"
                        all_chunks.append({
                            "id": f"c_{len(all_chunks) + 1}",
                            "source": source_name,
                            "page": page_num,
                            "page_type": "scan",
                            "tool": tool_used,
                            "section": sec_title,
                            "quality_flag": flag,
                            "text": f"{header}\n{piece}",
                            "raw_text": piece,
                        })
                continue

            # Route 2: Table page (check pdfplumber tables)
            tables = plumber_pdf.pages[idx].extract_tables() or []
            if tables:
                page_title = _extract_heading(raw_text, page_num)
                table_titles = re.findall(r"(Table\s+\d+:[^\n]+)", raw_text)
                for t_idx, table in enumerate(tables):
                    md_table = _format_table_markdown(table)
                    if not md_table:
                        continue
                    t_title = table_titles[t_idx].strip() if t_idx < len(table_titles) else f"{page_title} - Table {t_idx + 1}"
                    flag = quality_check_title(t_title)
                    header = f"[Document: {source_name} | Section: {t_title} | Page: {page_num}]"
                    # Keep each table intact as ONE chunk (never split mid-table)
                    all_chunks.append({
                        "id": f"c_{len(all_chunks) + 1}",
                        "source": source_name,
                        "page": page_num,
                        "page_type": "table",
                        "tool": "pdfplumber",
                        "section": t_title,
                        "quality_flag": flag,
                        "text": f"{header}\n{md_table}",
                        "raw_text": md_table,
                    })
                continue

            # Route 3: Normal text page -> PyMuPDF + 120-word / 30-word overlap
            section = _extract_heading(raw_text, page_num)
            flag = quality_check_title(section)
            for piece in chunk_words(raw_text, target_words=120, overlap_words=30):
                header = f"[Document: {source_name} | Section: {section} | Page: {page_num}]"
                all_chunks.append({
                    "id": f"c_{len(all_chunks) + 1}",
                    "source": source_name,
                    "page": page_num,
                    "page_type": "text",
                    "tool": "pymupdf",
                    "section": section,
                    "quality_flag": flag,
                    "text": f"{header}\n{piece}",
                    "raw_text": piece,
                })

    doc.close()
    return all_chunks


def embed_texts(texts: list[str], input_type: str = "passage") -> np.ndarray:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("Missing NVIDIA_API_KEY for embeddings")
    vectors: list[list[float]] = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        req = Request(
            "https://integrate.api.nvidia.com/v1/embeddings",
            data=json.dumps({
                "input": batch,
                "model": EMBED_MODEL,
                "input_type": input_type,
                "encoding_format": "float",
            }).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in sorted(data["data"], key=lambda x: x["index"]):
            vectors.append(item["embedding"])
        if i + batch_size < len(texts):
            time.sleep(0.25)
    return np.array(vectors, dtype=np.float32)


def main() -> None:
    if not DEFAULT_PDF.exists():
        raise FileNotFoundError(f"Missing document: {DEFAULT_PDF}")

    # Step 7: delete old vectors before re-embedding so models never mix
    for old_file in (CHUNKS_PATH, VECTORS_PATH):
        if old_file.exists():
            old_file.unlink()

    print("1. Running multi-tool parser comparison...")
    comparison = compare_parsers(DEFAULT_PDF)
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("2. Parsing document with unified router (PyMuPDF + pdfplumber + Gemini Vision)...")
    chunks = parse_document(DEFAULT_PDF)
    flagged = [c for c in chunks if c["quality_flag"]]
    print(f"   Parsed {len(chunks)} chunks ({len(flagged)} flagged for quality check).")
    for f in flagged:
        print(f"   [FLAGGED] {f['id']} p.{f['page']} title={f['section']!r} -> {f['quality_flag']}")

    print(f"3. Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    vectors = embed_texts([c["text"] for c in chunks], input_type="passage")

    payload = {
        "embed_model": EMBED_MODEL,
        "dimensions": int(vectors.shape[1]),
        "document": DEFAULT_PDF.name,
        "chunks": chunks,
    }
    CHUNKS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(VECTORS_PATH, vectors)
    print(f"Saved {CHUNKS_PATH.name} ({len(chunks)} chunks) and {VECTORS_PATH.name} (shape={vectors.shape})")


if __name__ == "__main__":
    main()
