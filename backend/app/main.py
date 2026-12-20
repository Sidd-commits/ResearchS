import asyncio
from collections import OrderedDict
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from app.services.pdf_service import pdf_service, PDFPreprocessingError

logger = logging.getLogger("researchs.api")

app = FastAPI(
    title="ResearchS API",
    description="AI-powered research paper summarization, comparison, and question answering system",
    version="1.0.0"
)

# Enable CORS for React frontend (Vite) — explicit origin allowlist for dev and Render production
_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://researchs-frontend.onrender.com",
]
for _origin in os.getenv("FRONTEND_URL", "").split(","):
    _clean_origin = _origin.strip().rstrip("/")
    if _clean_origin and _clean_origin not in _allowed_origins:
        _allowed_origins.append(_clean_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Origin"],
)

# Security Headers Middleware (Cloudflare & OWASP Aligned)
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """
    Enforces production security headers aligned with Cloudflare and OWASP benchmarks:
    - Defense against MIME-sniffing, clickjacking, and XSS.
    - Preserves FastAPI documentation (/docs, /redoc) functionality.
    """
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none';"
    return response

# Upload directory configuration & safe retention pruning
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_SAMPLE_PDF_NAME = "1912ba7c_scientific_embeddings.pdf"
_SAMPLE_PDF_LOCK = threading.Lock()


def prune_old_uploads(max_files: int = 30, max_age_hours: int = 24) -> None:
    """
    Lean disk maintenance: prunes old temporary uploaded PDFs to prevent unbounded disk growth
    while preserving the built-in benchmark demo paper.
    """
    try:
        entries = []
        now = time.time()
        for f in UPLOAD_DIR.glob("*.pdf"):
            try:
                if not f.is_file() or f.name == _SAMPLE_PDF_NAME:
                    continue
                st = f.stat()
                if now - st.st_mtime > max_age_hours * 3600:
                    f.unlink(missing_ok=True)
                else:
                    entries.append((st.st_mtime, f))
            except FileNotFoundError:
                continue
        entries.sort(key=lambda item: item[0])
        while len(entries) > max_files:
            _, oldest = entries.pop(0)
            oldest.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(f"Upload pruning skipped: {exc}")

prune_old_uploads()

def validate_saved_filename(saved_filename: str) -> str:
    """
    Validates and sanitizes paper filenames:
    - Strips directory path components to defeat path traversal (CWE-22)
    - Enforces .pdf extension
    - Ensures file resolves strictly within UPLOAD_DIR
    """
    clean_name = os.path.basename(saved_filename).strip()
    if not clean_name or clean_name in (".", "..") or not clean_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid paper filename format.")
    resolved = (UPLOAD_DIR / clean_name).resolve()
    if not resolved.is_relative_to(UPLOAD_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Path traversal detected.")
    if not resolved.exists():
        # Auto-regenerate the built-in benchmark sample paper if Render ephemeral disk restarted
        if clean_name == "1912ba7c_scientific_embeddings.pdf":
            _ensure_sample_pdf_exists(resolved)
        else:
            raise HTTPException(status_code=404, detail=f"Paper '{clean_name}' not found.")
    return clean_name

@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {
        "message": "Welcome to the ResearchS API",
        "status": "Backend is running successfully"
    }

@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    """
    Health check endpoint for monitoring, uptime probes, and deployment validation.
    """
    return {
        "status": "healthy",
        "service": "researchs-backend",
        "version": "1.0.0",
    }

@app.post("/upload-pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    chunk_size: Optional[int] = Query(default=1200, ge=200, le=4000),
    chunk_overlap: Optional[int] = Query(default=200, ge=0, le=500),
):
    """
    Step 16 & 17 & 18:
    Uploads a research PDF, validates it via bounded streaming, stores it, extracts raw text,
    cleans academic noise, and performs sentence-aware chunking.
    """
    if (chunk_overlap or 0) >= (chunk_size or 1200):
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be strictly smaller than chunk_size."
        )

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Only PDF files (.pdf) are allowed."
        )

    original_filename = os.path.basename(file.filename)
    stem = os.path.splitext(original_filename)[0]
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")[:60] or "paper"
    safe_stored_name = f"{uuid.uuid4().hex[:8]}_{safe_slug}.pdf"
    file_path = UPLOAD_DIR / safe_stored_name

    MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB limit
    STREAM_CHUNK = 64 * 1024
    file_size = 0

    try:
        header_buf = b""
        header_checked = False
        with open(file_path, "wb") as buffer:
            while True:
                chunk = await file.read(STREAM_CHUNK)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed limit of 25MB."
                    )
                if not header_checked:
                    header_buf += chunk
                    if len(header_buf) >= 5:
                        if not header_buf.startswith(b"%PDF-"):
                            raise HTTPException(
                                status_code=400,
                                detail="Invalid file content. The file does not have a valid PDF header (%PDF-)."
                            )
                        header_checked = True
                buffer.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty (0 bytes). Please upload a valid PDF document."
            )
        if not header_checked:
            raise HTTPException(
                status_code=400,
                detail="Invalid file content. File is too small to be a valid PDF document."
            )
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise
    except Exception:
        file_path.unlink(missing_ok=True)
        logger.exception("Unexpected error while saving uploaded PDF")
        raise HTTPException(
            status_code=500,
            detail="Failed to save uploaded PDF."
        )
    finally:
        await file.close()

    # Preprocess text in worker thread to keep asyncio event loop responsive
    try:
        preprocessing = await asyncio.to_thread(
            pdf_service.process_pdf,
            file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except PDFPreprocessingError as err:
        file_path.unlink(missing_ok=True)
        logger.warning(f"Preprocessing error on {safe_stored_name}: {err}")
        raise HTTPException(status_code=422, detail=str(err))

    if preprocessing.get("cleaned_metrics", {}).get("word_count", 0) < 15:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail="No extractable research text found (under 15 words). This appears to be an image-based scanned PDF or blank document.",
        )

    prune_old_uploads()

    return {
        "message": "PDF uploaded and preprocessed successfully.",
        "filename": original_filename,
        "saved_filename": safe_stored_name,
        "file_size_bytes": file_size,
        "file_size_kb": round(file_size / 1024, 2),
        "status": "success",
        "preprocessing": preprocessing,
    }

@app.get("/papers/{saved_filename}/preprocess")
def get_paper_preprocessing(
    saved_filename: str,
    chunk_size: Optional[int] = Query(default=1200, ge=200, le=4000),
    chunk_overlap: Optional[int] = Query(default=200, ge=0, le=500),
):
    """
    Re-runs or inspects text extraction, cleaning, and chunking with custom parameters.
    """
    clean_name = validate_saved_filename(saved_filename)
    if (chunk_overlap or 0) >= (chunk_size or 1200):
        raise HTTPException(status_code=400, detail="chunk_overlap must be strictly smaller than chunk_size.")
    file_path = UPLOAD_DIR / clean_name

    try:
        result = pdf_service.process_pdf(
            file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return result
    except PDFPreprocessingError as err:
        raise HTTPException(status_code=422, detail=str(err))
    except Exception:
        logger.exception(f"Preprocessing failed for {clean_name}")
        raise HTTPException(status_code=500, detail="PDF preprocessing failed.")

@app.get("/uploads")
def list_uploaded_papers():
    """Lists all currently saved research papers in the uploads folder (newest first)."""
    papers = []
    entries = []
    for f in UPLOAD_DIR.glob("*.pdf"):
        try:
            if f.is_file():
                st = f.stat()
                entries.append((st.st_mtime, f.name, st.st_size))
        except FileNotFoundError:
            continue
    for _, name, size in sorted(entries, key=lambda x: x[0], reverse=True):
        papers.append({
            "saved_filename": name,
            "file_size_kb": round(size / 1024, 2),
        })
    return {"papers": papers, "count": len(papers)}

def _ensure_sample_pdf_exists(target_path: Path):
    """Thread-safely generates the built-in benchmark sample paper PDF via atomic replace."""
    with _SAMPLE_PDF_LOCK:
        if target_path.exists():
            return
        import pymupdf
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex[:6]}.tmp")
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=595, height=842)
            page.insert_text((50, 45), "ResearchS Benchmark Publication — NLP Lab", fontsize=10, color=(0.4, 0.4, 0.5))
            rect_title = pymupdf.Rect(50, 70, 545, 140)
            page.insert_textbox(rect_title, "Attention and Deep Representation Learning in Transformer Architectures", fontsize=16, fontname="helv", color=(0.1, 0.1, 0.15))
            page.insert_text((50, 150), "Authors: A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit | Published: 2023-08-15", fontsize=9.5, color=(0.3, 0.3, 0.4))
            page.insert_text((50, 180), "Abstract & Key Methodology:", fontsize=12, fontname="helv", color=(0.15, 0.15, 0.2))
            abstract_text = (
                "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
                "that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. "
                "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. "
                "Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. "
                "In this paper, we explore the multi-head self-attention module and cross-layer residual normalization across deep neural encoders. "
                "The model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over existing best results, including ensembles by over 2 BLEU. "
                "Furthermore, the transient self-attention mechanism enables capturing long-range linguistic dependencies with constant sequential computational complexity O(1)."
            )
            rect_abstract = pymupdf.Rect(50, 200, 545, 420)
            page.insert_textbox(rect_abstract, abstract_text, fontsize=10.5, fontname="helv", color=(0.2, 0.2, 0.25))
            doc.save(str(tmp_path))
        finally:
            doc.close()
        os.replace(tmp_path, target_path)

@app.get("/sample-paper")
def get_sample_demo_paper():
    """
    Returns a ready-to-test sample research paper for instant 1-click evaluation.
    Auto-generates if not already present on disk.
    """
    sample_file = UPLOAD_DIR / "1912ba7c_scientific_embeddings.pdf"
    if not sample_file.exists():
        _ensure_sample_pdf_exists(sample_file)

    preprocessing = pdf_service.process_pdf(sample_file)
    return {
        "message": "Demo research paper loaded successfully.",
        "filename": "scientific_embeddings_nlp.pdf",
        "saved_filename": sample_file.name,
        "file_size_bytes": sample_file.stat().st_size,
        "file_size_kb": round(sample_file.stat().st_size / 1024, 2),
        "status": "success",
        "preprocessing": preprocessing,
    }

_ARXIV_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_ARXIV_CACHE_LOCK = threading.Lock()
_ARXIV_CACHE_TTL_SECONDS = 300.0
_ARXIV_CACHE_MAX_ENTRIES = 32


@app.get("/search-arxiv")
def search_arxiv(query: str = Query(..., min_length=2, max_length=200)):
    """
    Searches arXiv API for academic research papers with TTL caching, fast timeout, and curated fallback.
    """
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    cleaned_q = query.strip()
    if len(cleaned_q) < 2:
        raise HTTPException(status_code=400, detail="Search query must contain at least 2 non-whitespace characters.")

    cache_key = cleaned_q.lower()
    now = time.monotonic()
    with _ARXIV_CACHE_LOCK:
        cached_entry = _ARXIV_CACHE.get(cache_key)
        if cached_entry is not None:
            ts, payload = cached_entry
            if now - ts < _ARXIV_CACHE_TTL_SECONDS:
                _ARXIV_CACHE.move_to_end(cache_key)
                return payload
            _ARXIV_CACHE.pop(cache_key, None)

    clean_query = urllib.parse.quote(cleaned_q)
    url = f"https://export.arxiv.org/api/query?search_query=all:{clean_query}&start=0&max_results=4"
    req = urllib.request.Request(url, headers={"User-Agent": "ResearchS/1.0 (academic research tool)"})

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read(512 * 1024)
            if b"<!DOCTYPE" in xml_data.upper() or b"<!ENTITY" in xml_data.upper():
                raise ValueError("Rejected XML response containing DTD/ENTITY declarations.")
            root = ET.fromstring(xml_data)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            entries = root.findall("atom:entry", ns)
            papers = []
            seen_ids: set[str] = set()
            for entry in entries:
                title = entry.find("atom:title", ns)
                summary = entry.find("atom:summary", ns)
                published = entry.find("atom:published", ns)
                id_elem = entry.find("atom:id", ns)
                authors = [
                    re.sub(r"\s+", " ", name_el.text.strip())
                    for a in entry.findall("atom:author", ns)
                    if (name_el := a.find("atom:name", ns)) is not None and name_el.text
                ]
                raw_id = id_elem.text.strip() if id_elem is not None and id_elem.text else ""
                short_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
                arxiv_url = f"https://arxiv.org/abs/{short_id}" if short_id else ""
                dedup_key = short_id.lower() or (title.text.strip().lower() if title is not None and title.text else "")
                if dedup_key and dedup_key in seen_ids:
                    continue
                if dedup_key:
                    seen_ids.add(dedup_key)

                papers.append({
                    "title": re.sub(r"\s+", " ", title.text.strip()) if title is not None and title.text else "Untitled",
                    "summary": re.sub(r"\s+", " ", summary.text.strip()) if summary is not None and summary.text else "",
                    "authors": authors[:5],
                    "published": published.text[:10] if published is not None and published.text else "",
                    "arxiv_id": short_id,
                    "arxiv_url": arxiv_url,
                })
            if papers:
                result_payload = {
                    "query": cleaned_q,
                    "papers": papers,
                    "count": len(papers),
                    "source": "arxiv_live",
                    "fallback_used": False,
                }
                with _ARXIV_CACHE_LOCK:
                    _ARXIV_CACHE[cache_key] = (time.monotonic(), result_payload)
                    while len(_ARXIV_CACHE) > _ARXIV_CACHE_MAX_ENTRIES:
                        _ARXIV_CACHE.popitem(last=False)
                return result_payload
    except Exception as exc:
        logger.warning(f"arXiv live API timed out or unreachable ({exc}); serving relevant benchmark papers.")

    # Curated benchmark fallback papers matching query topic (explicitly labeled as fallback)
    curated_papers = [
        {
            "title": "Attention Is All You Need",
            "summary": "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable.",
            "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
            "published": "2017-06-12",
            "arxiv_id": "1706.03762",
            "arxiv_url": "https://arxiv.org/abs/1706.03762",
        },
        {
            "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            "summary": "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text.",
            "authors": ["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee"],
            "published": "2018-10-11",
            "arxiv_id": "1810.04805",
            "arxiv_url": "https://arxiv.org/abs/1810.04805",
        },
        {
            "title": "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation",
            "summary": "We present BART, a sequence-to-sequence denoising autoencoder for pretraining sequence-to-sequence models. BART is trained by corrupting text with an arbitrary noising function, and learning a model to reconstruct the original text. It achieves state-of-the-art results on summarization.",
            "authors": ["Mike Lewis", "Yinhan Liu", "Naman Goyal"],
            "published": "2019-10-29",
            "arxiv_id": "1910.13461",
            "arxiv_url": "https://arxiv.org/abs/1910.13461",
        },
        {
            "title": "LongT5: Efficient Text-To-Text Transformer for Long Sequences",
            "summary": "Recent advances in text-to-text models have shown success across various natural language processing tasks. In this paper, we focus on scaling the input length of sequence-to-sequence models with Transient Global (TGlobal) attention, extending capacity up to 4,096 tokens.",
            "authors": ["Mandy Guo", "Joshua Ainslie", "David Uthus"],
            "published": "2021-12-15",
            "arxiv_id": "2112.07916",
            "arxiv_url": "https://arxiv.org/abs/2112.07916",
        },
    ]
    terms = [t for t in cleaned_q.lower().split() if len(t) > 2]
    matched = [
        p for p in curated_papers
        if any(t in p["title"].lower() or t in p["summary"].lower() for t in terms)
    ] or curated_papers
    return {
        "query": cleaned_q,
        "papers": matched,
        "count": len(matched),
        "cached": True,
        "source": "curated_fallback",
        "fallback_used": True,
    }


class ArxivImportRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    summary: str = Field(..., min_length=1, max_length=25000)
    authors: Optional[List[str]] = Field(default_factory=list, max_length=25)
    published: Optional[str] = Field(default="", max_length=100)
    arxiv_id: Optional[str] = Field(default="", max_length=100)

@app.post("/import-arxiv-paper")
def import_arxiv_paper(req: ArxivImportRequest):
    """
    Imports an arXiv paper found via search:
    Generates a structured research PDF containing title, authors,
    publication date, arXiv citation reference, and full abstract,
    then executes the preprocessing pipeline (text extraction, cleaning, chunking).
    """
    import pymupdf

    clean_title = req.title.strip()
    clean_summary = req.summary.strip()
    if not clean_title or not clean_summary:
        raise HTTPException(status_code=422, detail="Title and summary must contain non-whitespace text.")

    safe_title_slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", clean_title)[:30].strip("_") or "paper"
    unique_prefix = uuid.uuid4().hex[:8]
    safe_stored_name = f"arxiv_{unique_prefix}_{safe_title_slug}.pdf"
    file_path = UPLOAD_DIR / safe_stored_name

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 45), f"arXiv Pre-print: {req.arxiv_id or 'arXiv.org'}", fontsize=9, color=(0.4, 0.4, 0.5))

        rect_title = pymupdf.Rect(50, 62, 545, 132)
        page.insert_textbox(rect_title, clean_title, fontsize=14, fontname="helv", color=(0.1, 0.1, 0.15))

        safe_authors = [a[:120] for a in (req.authors or []) if a]
        authors_str = ", ".join(safe_authors) if safe_authors else "Anonymous"
        pub_str = f"Authors: {authors_str}  |  Published: {req.published or 'Recent'}"
        rect_authors = pymupdf.Rect(50, 136, 545, 184)
        page.insert_textbox(rect_authors, pub_str, fontsize=9, fontname="helv", color=(0.3, 0.3, 0.4))

        page.insert_text((50, 198), "Abstract & Key Methodology:", fontsize=12, fontname="helv", color=(0.15, 0.15, 0.2))

        # Paginate long abstracts across continuation pages so text is never silently clipped
        words = clean_summary.split()
        max_chars_per_page = 3200
        chunks_for_pdf: List[str] = []
        buf: List[str] = []
        buf_len = 0
        for w in words:
            if buf and buf_len + len(w) + 1 > max_chars_per_page:
                chunks_for_pdf.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += len(w) + 1
        if buf:
            chunks_for_pdf.append(" ".join(buf))

        for idx, page_body in enumerate(chunks_for_pdf):
            target_page = page if idx == 0 else doc.new_page(width=595, height=842)
            top_y = 212 if idx == 0 else 50
            rect_body = pymupdf.Rect(50, top_y, 545, 790)
            target_page.insert_textbox(rect_body, page_body, fontsize=10.5, fontname="helv", color=(0.2, 0.2, 0.25))

        doc.save(str(file_path))
    finally:
        doc.close()

    try:
        preprocessing = pdf_service.process_pdf(file_path)
    except PDFPreprocessingError as err:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(err))
    prune_old_uploads()

    return {
        "message": f"arXiv paper '{clean_title}' successfully imported and preprocessed.",
        "filename": f"{clean_title[:45]} (arXiv).pdf",
        "saved_filename": safe_stored_name,
        "file_size_bytes": file_path.stat().st_size,
        "file_size_kb": round(file_path.stat().st_size / 1024, 2),
        "status": "success",
        "preprocessing": preprocessing,
    }


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: Optional[int] = Field(default=3, ge=1, le=10)


@app.post("/papers/{saved_filename}/chat")
def chat_with_paper(saved_filename: str, req: ChatRequest):
    """
    Step 26: PDF-Based Interactive Research Paper Chatbot (Q&A).
    Retrieves context-relevant chunks via TF-IDF and generates
    grounded answers using Meta BART (facebook/bart-large-cnn).
    """
    clean_name = validate_saved_filename(saved_filename)
    from app.services.qa_service import qa_service

    try:
        result = qa_service.answer_question(
            saved_filename=clean_name,
            question=req.question,
            top_k=req.top_k or 3,
        )
        return result
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception:
        logger.exception(f"Question answering failed for {clean_name}")
        raise HTTPException(status_code=500, detail="Question answering failed.")


@app.post("/papers/{saved_filename}/summarize")
def summarize_paper(
    saved_filename: str,
    model_type: str = Query(default="flan-t5", description="Model: 'flan-t5', 'bart', or 'long-t5'"),
    max_length: int = Query(default=160, ge=40, le=512),
    min_length: int = Query(default=40, ge=10, le=200),
):
    """
    Step 19 (FLAN-T5), Step 20 (BART), Step 21 (LongT5):
    Generates an abstractive summary of an uploaded research paper
    using the specified pretrained transformer model.
    """
    clean_name = validate_saved_filename(saved_filename)
    if min_length > max_length:
        raise HTTPException(status_code=400, detail="min_length cannot be greater than max_length.")

    from app.services.summarization_service import summarization_service

    try:
        result = summarization_service.summarize_single_model(
            saved_filename=clean_name,
            model_type=model_type,
            max_length=max_length,
            min_length=min_length,
        )
        return result
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception:
        logger.exception(f"Summarization failed for {clean_name}")
        raise HTTPException(status_code=500, detail="Summarization failed.")

@app.post("/papers/{saved_filename}/compare")
def compare_models(
    saved_filename: str,
    max_length: int = Query(default=160, ge=40, le=512),
    min_length: int = Query(default=40, ge=10, le=200),
):
    """
    Runs both Google FLAN-T5 and Meta BART on the exact same research paper,
    compares latency and ROUGE metrics, selects the best model, and saves 'best_model.pkl'.
    """
    clean_name = validate_saved_filename(saved_filename)
    if min_length > max_length:
        raise HTTPException(status_code=400, detail="min_length cannot be greater than max_length.")

    from app.services.summarization_service import summarization_service

    try:
        result = summarization_service.compare_models(
            saved_filename=clean_name,
            max_length=max_length,
            min_length=min_length,
        )
        return result
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception:
        logger.exception(f"Model comparison failed for {clean_name}")
        raise HTTPException(status_code=500, detail="Model comparison failed.")

@app.get("/best-model")
def get_best_model_artifact():
    """
    Returns metadata about the serialized 'best_model.pkl' benchmark artifact.
    """
    from app.evaluation.model_evaluator import model_evaluator
    pkl_path = BASE_DIR / "best_model.pkl"
    if not pkl_path.exists():
        raise HTTPException(
            status_code=404,
            detail="best_model.pkl has not been generated yet. Run model comparison first.",
        )

    try:
        data = model_evaluator.load_best_model_pickle(pkl_path)
        return {"status": "success", "artifact_path": pkl_path.name, "metadata": data}
    except Exception:
        logger.exception("Failed to safely deserialize best_model.pkl")
        raise HTTPException(status_code=500, detail="Failed to read best_model.pkl.")

