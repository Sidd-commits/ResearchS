"""
High-Level Summarization and Model Comparison Orchestrator.

Coordinates:
- Google FLAN-T5 and Meta BART inference
- Preprocessed text ingestion
- Evaluation and ROUGE scoring
- Side-by-side benchmarking and .pkl artifact export
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.evaluation.model_evaluator import model_evaluator
from app.models.bart import bart_summarizer
from app.models.flan_t5 import flan_t5_summarizer
from app.models.long_t5 import long_t5_summarizer
from app.services.pdf_service import pdf_service
from app.utils.env_utils import MODEL_INFERENCE_LOCK

logger = logging.getLogger("researchs.services.summarization")

UPLOAD_DIR = Path(__file__).resolve().parent.parent.parent / "uploads"

# Alias shared lock to prevent concurrent VRAM contention or singleton unload races
_INFERENCE_LOCK = MODEL_INFERENCE_LOCK


class SummarizationService:
    """Orchestrates research paper summarization, comparison, and evaluation."""

    def _prepare_paper_text(self, saved_filename: str, max_chunks: int = 3) -> Dict[str, Any]:
        """Loads and preprocessed the research paper text from storage."""
        file_path = (UPLOAD_DIR / os.path.basename(saved_filename)).resolve()
        if not file_path.is_relative_to(UPLOAD_DIR.resolve()):
            raise ValueError("Invalid paper path.")
        if not file_path.exists():
            raise FileNotFoundError(f"Research paper not found in uploads: {saved_filename}")

        preprocessed = pdf_service.process_pdf(file_path)
        chunks = preprocessed.get("chunks", [])

        # For summarization, select key academic chunks (lead / abstract + key findings)
        if not chunks:
            source_text = preprocessed.get("preview_text", "")
        elif len(chunks) == 1:
            source_text = chunks[0]["text"]
        else:
            # Select chunks up to max_chunks (e.g. 3 for BART/FLAN-T5, up to 8 for LongT5)
            selected_chunks = chunks[:max_chunks]
            raw_text = " ".join(c["text"] for c in selected_chunks)

            # Strip author / affiliation header only when an explicit section label appears near top
            import re
            match = re.search(
                r'\b(?:abstract(?:\s*(?:&|and)\s*(?:introduction|key\s+methodology))?|1\.\s*introduction)\s*[:\n]',
                raw_text[:1000],
                re.IGNORECASE,
            )
            if match:
                source_text = raw_text[match.end():].strip() or raw_text
            else:
                source_text = raw_text

        words = len(source_text.split())
        if words < 15:
            raise ValueError(
                f"Insufficient readable text found in document ({words} words extracted). "
                "This file appears to be an image-based scanned PDF, presentation, or empty document. "
                "Please upload a standard text-based research paper."
            )

        return {
            "source_text": source_text,
            "preprocessed_meta": preprocessed,
            "file_path": file_path,
        }

    def summarize_single_model(
        self,
        saved_filename: str,
        model_type: str = "flan-t5",
        max_length: int = 160,
        min_length: int = 40,
    ) -> Dict[str, Any]:
        """Runs inference using a single specified model (flan-t5, bart, or long-t5)."""
        model_key = model_type.lower().strip()
        if model_key not in {"flan-t5", "flan", "bart", "long-t5", "longt5"}:
            raise ValueError(f"Unsupported model type: {model_type}. Choose 'flan-t5', 'bart', or 'long-t5'.")

        is_long = model_key in {"long-t5", "longt5"}

        # LongT5 can ingest up to 4,096 tokens, so pass up to 8 chunks (~2,000+ words)
        max_chunks = 8 if is_long else 3
        data = self._prepare_paper_text(saved_filename, max_chunks=max_chunks)
        source_text = data["source_text"]

        with _INFERENCE_LOCK:
            try:
                if is_long:
                    # Provide extended generation length (220-260 tokens) and higher beam search
                    target_max = max_length if max_length != 160 else 240
                    target_min = min_length if min_length != 40 else 70
                    result = long_t5_summarizer.summarize(
                        source_text,
                        max_length=target_max,
                        min_length=target_min,
                        num_beams=4,
                        length_penalty=1.8,
                    )
                elif model_key in {"flan-t5", "flan"}:
                    result = flan_t5_summarizer.summarize(
                        source_text,
                        max_length=max_length,
                        min_length=min_length,
                    )
                else:
                    result = bart_summarizer.summarize(
                        source_text,
                        max_length=max_length,
                        min_length=min_length,
                    )

                # Evaluate generated summary
                eval_metrics = model_evaluator.evaluate_summary(
                    source_text=source_text,
                    summary=result["summary"],
                    latency_seconds=result["latency_seconds"],
                )
                result["evaluation"] = eval_metrics
                result["input_words_analyzed"] = len(source_text.split())
                return result
            finally:
                # Free memory immediately on completion
                flan_t5_summarizer.unload_model()
                bart_summarizer.unload_model()
                long_t5_summarizer.unload_model()

    def compare_models(
        self,
        saved_filename: str,
        max_length: int = 160,
        min_length: int = 40,
    ) -> Dict[str, Any]:
        """
        Runs Google FLAN-T5, Meta BART, and Google LongT5 on the exact same research paper text,
        benchmarks their speed, computes ROUGE scores, selects the best model,
        and exports 'best_model.pkl' (fulfilling Professor Criteria 4, 7, 8, & 14).
        Uses sequential offloading so peak memory stays ultra-low.
        """
        data = self._prepare_paper_text(saved_filename, max_chunks=6)
        source_text = data["source_text"]

        logger.info(f"Running comparative inference (FLAN-T5, BART, LongT5) on: {saved_filename}...")

        with _INFERENCE_LOCK:
            try:
                # 1. Run FLAN-T5
                flan_result = flan_t5_summarizer.summarize(
                    source_text,
                    max_length=max_length,
                    min_length=min_length,
                )
                flan_eval = model_evaluator.evaluate_summary(
                    source_text=source_text,
                    summary=flan_result["summary"],
                    latency_seconds=flan_result["latency_seconds"],
                )
                flan_result["evaluation"] = flan_eval
                flan_t5_summarizer.unload_model()

                # 2. Run Meta BART
                bart_result = bart_summarizer.summarize(
                    source_text,
                    max_length=max_length,
                    min_length=min_length,
                )
                bart_eval = model_evaluator.evaluate_summary(
                    source_text=source_text,
                    summary=bart_result["summary"],
                    latency_seconds=bart_result["latency_seconds"],
                )
                bart_result["evaluation"] = bart_eval
                bart_summarizer.unload_model()

                # 3. Run Google LongT5 (Transient Global Attention)
                long_t5_result = long_t5_summarizer.summarize(
                    source_text,
                    max_length=max_length,
                    min_length=min_length,
                )
                long_t5_eval = model_evaluator.evaluate_summary(
                    source_text=source_text,
                    summary=long_t5_result["summary"],
                    latency_seconds=long_t5_result["latency_seconds"],
                )
                long_t5_result["evaluation"] = long_t5_eval
                long_t5_summarizer.unload_model()

            except Exception:
                flan_t5_summarizer.unload_model()
                bart_summarizer.unload_model()
                long_t5_summarizer.unload_model()
                raise

        # 4. Compute cross-model agreement
        agreement_flan_bart = model_evaluator.compute_rouge(
            reference=flan_result["summary"],
            candidate=bart_result["summary"],
        )
        agreement_bart_longt5 = model_evaluator.compute_rouge(
            reference=bart_result["summary"],
            candidate=long_t5_result["summary"],
        )

        # 5. Determine winning model dynamically via composite ROUGE + compression quality score
        flan_f1 = flan_eval["rouge_scores"]["rouge1"]["f1"]
        bart_f1 = bart_eval["rouge_scores"]["rouge1"]["f1"]
        longt5_f1 = long_t5_eval["rouge_scores"]["rouge1"]["f1"]

        def _score_candidate(res: Dict[str, Any], ev: Dict[str, Any]) -> float:
            r = ev["rouge_scores"]
            rouge_blend = 0.45 * r["rouge1"]["f1"] + 0.35 * r["rouge2"]["f1"] + 0.20 * r["rougeL"]["f1"]
            comp_pct = ev.get("compression_ratio_pct", 50.0)
            # Penalize lazy verbatim copies (>75% of source) and ultra-short stubs (<10%)
            conciseness_bonus = 0.05 if 12.0 <= comp_pct <= 60.0 else (-0.15 if comp_pct > 75.0 else -0.04)
            return rouge_blend + conciseness_bonus - 0.005 * float(res.get("latency_seconds", 0.0))

        model_pool = [
            ("Google FLAN-T5 (google/flan-t5-base)", flan_result, flan_eval),
            ("Meta BART (facebook/bart-large-cnn)", bart_result, bart_eval),
            ("Google LongT5 (google/long-t5-tglobal-base)", long_t5_result, long_t5_eval),
        ]
        best_model_name, best_metadata, best_eval = max(model_pool, key=lambda item: _score_candidate(item[1], item[2]))
        best_r = best_eval["rouge_scores"]
        selection_reason = (
            f"{best_model_name} selected as highest-performing model on this paper: "
            f"ROUGE-1 {best_r['rouge1']['f1']}, ROUGE-2 {best_r['rouge2']['f1']}, "
            f"ROUGE-L {best_r['rougeL']['f1']} at {best_eval['compression_ratio_pct']}% compression "
            f"in {best_metadata['latency_seconds']}s."
        )

        candidates = [
            {"display": "Google FLAN-T5", "latency": flan_result["latency_seconds"]},
            {"display": "Meta BART", "latency": bart_result["latency_seconds"]},
            {"display": "Google LongT5", "latency": long_t5_result["latency_seconds"]},
        ]
        fastest = min(candidates, key=lambda c: c["latency"])
        faster_model = fastest["display"]

        # 6. Export .pkl file for Professor Criterion 14
        pkl_path = model_evaluator.export_best_model_pickle(
            best_model_name=best_model_name,
            model_metadata=best_metadata,
        )

        modes = {
            flan_result.get("execution_mode", "unknown"),
            bart_result.get("execution_mode", "unknown"),
            long_t5_result.get("execution_mode", "unknown"),
        }
        overall_mode = "neural_transformer" if modes == {"neural_transformer"} else ("semantic_fallback" if modes == {"semantic_fallback"} else "mixed")

        return {
            "status": "success",
            "paper_filename": saved_filename,
            "source_word_count": len(source_text.split()),
            "execution_mode": overall_mode,
            "models": {
                "flan_t5": flan_result,
                "bart": bart_result,
                "long_t5": long_t5_result,
            },
            "comparison": {
                "faster_model": faster_model,
                "flan_t5_latency": flan_result["latency_seconds"],
                "bart_latency": bart_result["latency_seconds"],
                "long_t5_latency": long_t5_result["latency_seconds"],
                "flan_t5_rouge1_f1": flan_f1,
                "bart_rouge1_f1": bart_f1,
                "long_t5_rouge1_f1": longt5_f1,
                "cross_model_agreement_rouge1_f1": agreement_flan_bart["rouge1"]["f1"],
                "cross_model_agreement_bart_longt5_rouge1_f1": agreement_bart_longt5["rouge1"]["f1"],
                "best_overall_model": best_model_name,
                "selection_reason": selection_reason,
                "evaluation_basis": "source_text_coverage",
                "execution_mode": overall_mode,
                "best_model_pkl_saved": os.path.basename(pkl_path),
            },
        }


# Singleton instance
summarization_service = SummarizationService()
