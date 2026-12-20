"""
PDF-Based Question Answering and Research Paper Chatbot Service.

Provides context-grounded retrieval-augmented generation (RAG) over
uploaded research paper chunks using TF-IDF ranking and Meta BART (facebook/bart-large-cnn).
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models.bart import bart_summarizer
from app.services.pdf_service import pdf_service
from app.utils.env_utils import is_constrained_environment, MODEL_INFERENCE_LOCK
from app.utils.summarization_nlp import compress_academic_sentence, extract_clean_sentences

logger = logging.getLogger("researchs.services.qa")

UPLOAD_DIR = Path(__file__).resolve().parent.parent.parent / "uploads"

# Shared GPU lock preventing race conditions with summarization_service on bart_summarizer
_QA_LOCK = MODEL_INFERENCE_LOCK


def _rank_relevant_sentences(question: str, snippets: List[str], max_sentences: int = 3) -> List[str]:
    """Selects substantive sentences from retrieved chunks ranked by TF-IDF & lexical overlap."""
    q_terms = {w for w in re.findall(r"[a-zA-Z0-9]{3,}", question.lower())}
    candidates: List[str] = []
    seen: set[str] = set()

    for snippet in snippets:
        for sent in extract_clean_sentences(snippet):
            key = sent.lower()
            if key not in seen:
                seen.add(key)
                candidates.append(sent)

    if not candidates:
        return []

    # Score candidate sentences with TF-IDF cosine similarity + keyword overlap + academic intent clues
    q_wants_metric = bool(re.search(r"\b(bleu|rouge|f1|accuracy|score|percent|latency|benchmark|result|achieve)\b", question, re.I))
    q_wants_limit = bool(re.search(r"\b(limit\w*|drawback\w*|weakness\w*|challenge\w*|future|degrade\w*)\b", question, re.I))
    q_wants_dataset = bool(re.search(r"\b(dataset\w*|corpus|corpora|benchmark\w*|experiment\w*|evaluat\w*|split\w*)\b", question, re.I))

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(candidates)
        q_vec = vec.transform([question])
        tfidf_sims = cosine_similarity(q_vec, mat).flatten()
    except Exception:
        tfidf_sims = [0.0] * len(candidates)

    scored: List[tuple[float, int, str]] = []
    for idx, sent in enumerate(candidates):
        s_terms = set(re.findall(r"[a-zA-Z0-9]{3,}", sent.lower()))
        overlap = len(q_terms & s_terms)
        intent_boost = 0.0
        if q_wants_metric and re.search(r"\d+(?:\.\d+)?|\b(?:bleu|rouge|f1|accuracy|outperform)\b", sent, re.I):
            intent_boost += 0.9
        if q_wants_limit and re.search(r"\b(however|degrade\w*|limit\w*|challenge\w*|struggle\w*|malformed|shortcoming|future)\b", sent, re.I):
            intent_boost += 1.4
        if q_wants_dataset and re.search(r"\b(dataset\w*|benchmark|arxiv|wmt|cnn|squad|validation|split\w*|evaluat\w*)\b", sent, re.I):
            intent_boost += 0.8
        total_score = float(tfidf_sims[idx]) * 2.0 + overlap * 0.4 + intent_boost
        scored.append((total_score, -idx, sent))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [c[2] for c in scored[:max_sentences]]


def _build_fallback_answer(question: str, snippets: List[str]) -> str:
    """Synthesizes a concise, question-grounded answer from top retrieved sentences."""
    if not snippets:
        return "No context available in the paper to answer this question."
    top_sentences = _rank_relevant_sentences(question, snippets, max_sentences=2)
    if top_sentences:
        compressed = [compress_academic_sentence(s, max_words=32) for s in top_sentences]
        return " ".join(compressed)
    return snippets[0][:240].strip()


class QAService:
    """Service to answer questions grounded in research paper content."""

    def __init__(self, upload_dir: Path = UPLOAD_DIR, max_tfidf_cache: int = 16) -> None:
        self.upload_dir = upload_dir
        self._max_tfidf_cache = max_tfidf_cache
        self._tfidf_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._tfidf_lock = threading.Lock()

    def answer_question(
        self,
        saved_filename: str,
        question: str,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Retrieves relevant paper chunks for the user question and generates
        a context-grounded answer using Meta BART (facebook/bart-large-cnn).
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        safe_filename = os.path.basename(saved_filename).strip()
        file_path = self.upload_dir / safe_filename
        if not file_path.exists():
            raise FileNotFoundError(f"Paper '{safe_filename}' not found.")

        # Process PDF to get structured chunks
        processed = pdf_service.process_pdf(file_path)
        chunks_meta = processed.get("chunks", [])

        if not chunks_meta:
            raw_text = processed.get("preview_text", "")
            if not raw_text:
                raise ValueError("Could not extract readable text from paper for question answering.")
            chunk_texts = [raw_text]
            chunks_meta = [{"chunk_index": 0, "char_count": len(raw_text), "text": raw_text}]
        else:
            chunk_texts = [c.get("text", "") for c in chunks_meta]

        start_time = time.time()

        # Step 1: Lexical & semantic chunk retrieval via cached TF-IDF index
        try:
            stat = file_path.stat()
            tfidf_key = (
                str(file_path.resolve()),
                stat.st_mtime_ns,
                stat.st_size,
                len(chunk_texts),
                chunk_texts[0][:64],
                chunk_texts[-1][-64:],
            )
            with self._tfidf_lock:
                cached_index = self._tfidf_cache.get(tfidf_key)
                if cached_index is not None:
                    self._tfidf_cache.move_to_end(tfidf_key)
            if cached_index is not None:
                vectorizer, tfidf_matrix = cached_index
            else:
                vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                tfidf_matrix = vectorizer.fit_transform(chunk_texts)
                with self._tfidf_lock:
                    self._tfidf_cache[tfidf_key] = (vectorizer, tfidf_matrix)
                    while len(self._tfidf_cache) > self._max_tfidf_cache:
                        self._tfidf_cache.popitem(last=False)

            query_vec = vectorizer.transform([cleaned_question])
            similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

            # Rank chunk indices by similarity descending
            ranked_indices = similarities.argsort()[::-1]
        except Exception as e:
            logger.warning(f"TF-IDF vectorization warning: {e}. Defaulting to first chunks.")
            ranked_indices = list(range(min(top_k, len(chunk_texts))))
            similarities = [0.5] * len(chunk_texts)

        # Select top-k chunks
        selected_indices = ranked_indices[: min(top_k, len(chunk_texts))]
        retrieved_snippets = []
        referenced_chunks = []

        for idx in selected_indices:
            score = float(similarities[idx]) if idx < len(similarities) else 0.0
            snippet = chunk_texts[idx]
            retrieved_snippets.append(snippet)
            ref_item: Dict[str, Any] = {
                "chunk_index": int(chunks_meta[idx].get("chunk_index", idx)),
                "similarity_score": round(score, 3),
                "preview": snippet[:180] + ("..." if len(snippet) > 180 else ""),
            }
            if chunks_meta[idx].get("page_numbers"):
                ref_item["page_numbers"] = chunks_meta[idx]["page_numbers"]
            referenced_chunks.append(ref_item)

        top_sim = referenced_chunks[0]["similarity_score"] if referenced_chunks else 0.0
        q_terms = {w for w in re.findall(r"[a-zA-Z0-9]{3,}", cleaned_question.lower())}
        # Ignore ultra-generic question stop-words when verifying topical overlap
        q_content_terms = q_terms - {
            "what", "does", "this", "paper", "that", "with", "from", "have", "were", "about",
            "which", "when", "where", "how", "why", "who", "are", "the", "and", "for", "into",
            "using", "used", "main", "key", "give", "tell", "explain", "describe", "summarize",
        }
        has_any_overlap = bool(
            q_content_terms
            and any(term in " ".join(retrieved_snippets).lower() for term in q_content_terms)
        )
        if top_sim < 0.02 and q_content_terms and not has_any_overlap:
            return {
                "question": cleaned_question,
                "answer": (
                    "I could not find relevant information answering that question in the uploaded paper. "
                    "Try rephrasing with terms or concepts covered in this document."
                ),
                "referenced_chunks": [],
                "context_chunks_used": 0,
                "top_similarity": 0.0,
                "latency_seconds": round(time.time() - start_time, 3),
                "model": "Meta BART (RAG Grounded)",
                "execution_mode": "no_match",
                "mode_note": "No matching terms or passages were found in the paper context.",
            }

        # Lead with highest-relevance sentences so BART's bidirectional encoder focuses on question facts
        lead_sentences = _rank_relevant_sentences(cleaned_question, retrieved_snippets, max_sentences=3)
        lead_block = " ".join(lead_sentences)
        combined_context = "\n".join(retrieved_snippets)
        grounded_input = (
            f"{lead_block}\n\n{combined_context}" if lead_block else combined_context
        )[:3200]

        # Step 2: Run Meta BART inference under shared hardware lock
        with _QA_LOCK:
            if is_constrained_environment():
                answer_text = _build_fallback_answer(cleaned_question, retrieved_snippets)
                return {
                    "question": cleaned_question,
                    "answer": answer_text,
                    "referenced_chunks": referenced_chunks,
                    "context_chunks_used": len(selected_indices),
                    "top_similarity": top_sim,
                    "latency_seconds": round(time.time() - start_time, 3),
                    "model": "Meta BART (RAG Grounded)",
                    "execution_mode": "semantic_rag_fallback",
                    "mode_note": "Grounded sentence synthesis from TF-IDF retrieved chunks (constrained RAM environment).",
                }

            raw_answer = ""
            used_fallback = False
            try:
                bart_summarizer.load_model()

                if getattr(bart_summarizer, "_use_fallback", False) or bart_summarizer.model is None or bart_summarizer.tokenizer is None:
                    answer_text = _build_fallback_answer(cleaned_question, retrieved_snippets)
                    return {
                        "question": cleaned_question,
                        "answer": answer_text,
                        "referenced_chunks": referenced_chunks,
                        "context_chunks_used": len(selected_indices),
                        "top_similarity": top_sim,
                        "latency_seconds": round(time.time() - start_time, 3),
                        "model": "Meta BART (RAG Grounded)",
                        "execution_mode": "semantic_rag_fallback",
                        "mode_note": "Grounded sentence synthesis from TF-IDF retrieved chunks (model weights unavailable).",
                    }

                import torch

                device = bart_summarizer.device
                tokenizer = bart_summarizer.tokenizer
                model = bart_summarizer.model

                inputs = tokenizer(
                    grounded_input,
                    return_tensors="pt",
                    max_length=1024,
                    truncation=True,
                ).to(device)

                try:
                    with torch.no_grad():
                        output_ids = model.generate(
                            inputs["input_ids"],
                            attention_mask=inputs.get("attention_mask"),
                            max_length=180,
                            min_length=25,
                            num_beams=4,
                            length_penalty=1.4,
                            early_stopping=True,
                            no_repeat_ngram_size=3,
                            forced_bos_token_id=0,
                        )

                    raw_answer = tokenizer.decode(
                        output_ids[0],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ).strip()
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    logger.warning(f"CUDA memory pressure or generation error in QAService BART ({exc}). Falling back to extracted context.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    used_fallback = True
                    raw_answer = _build_fallback_answer(cleaned_question, retrieved_snippets)

            finally:
                # Immediate VRAM purging to preserve GPU stability
                bart_summarizer.unload_model()

        if not raw_answer:
            used_fallback = True
            raw_answer = _build_fallback_answer(cleaned_question, retrieved_snippets)

        latency = round(time.time() - start_time, 3)

        response: Dict[str, Any] = {
            "question": cleaned_question,
            "answer": raw_answer,
            "referenced_chunks": referenced_chunks,
            "context_chunks_used": len(selected_indices),
            "top_similarity": top_sim,
            "latency_seconds": latency,
            "model": "Meta BART (RAG Grounded)" if used_fallback else f"Meta BART ({bart_summarizer.model_name})",
            "execution_mode": "semantic_rag_fallback" if used_fallback else "neural_bart",
        }
        if used_fallback:
            response["mode_note"] = "Fell back to grounded TF-IDF synthesis due to runtime memory/generation error."
        return response


qa_service = QAService()
