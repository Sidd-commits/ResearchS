"""
Google FLAN-T5 Model Integration for Academic Paper Summarization.

FLAN-T5 (Fine-tuned Language Net - Text-to-Text Transfer Transformer) is an
encoder-decoder architecture pretrained on a diverse blend of NLP tasks.
It follows instructions exceptionally well and produces concise, factual abstracts.
"""

from __future__ import annotations

import os
import re
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("researchs.models.flan_t5")

from app.utils.env_utils import is_constrained_environment
from app.utils.summarization_nlp import synthesize_model_summary


class FlanT5Summarizer:
    """Wrapper class for Google FLAN-T5 summarization model."""

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = None
        self._is_loaded = False
        self._use_fallback = False

    def load_model(self) -> None:
        """Loads model and tokenizer to memory (lazy loaded on first request)."""
        if self._is_loaded:
            return

        if is_constrained_environment():
            logger.info("Memory-constrained cloud environment detected (Render 512MB). Activating fast semantic summarizer.")
            self._is_loaded = True
            self._use_fallback = True
            return

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading FLAN-T5 model weights: {self.model_name}...")

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            load_kwargs = {"low_cpu_mem_usage": True}
            try:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    dtype=torch_dtype,
                    **load_kwargs,
                ).to(self.device)
            except (TypeError, ValueError):
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch_dtype,
                    **load_kwargs,
                ).to(self.device)
            self.model.eval()
            self._is_loaded = True
            self._use_fallback = False
            logger.info(f"FLAN-T5 loaded successfully onto device: {self.device}")
        except Exception as exc:
            logger.warning(f"FLAN-T5 weights could not be loaded into memory ({exc}). Activating resilient fallback.")
            self._is_loaded = True
            self._use_fallback = True

    def unload_model(self) -> None:
        """Frees model and tokenizer from GPU and RAM."""
        if self.model is None and self.tokenizer is None:
            self._is_loaded = False
            self._use_fallback = False
            return

        import gc
        logger.info(f"Unloading FLAN-T5 model to free memory...")
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        self._is_loaded = False
        self._use_fallback = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def summarize(
        self,
        text: str,
        max_length: int = 160,
        min_length: int = 40,
        num_beams: int = 4,
        length_penalty: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Generates an abstractive summary of input academic text.
        """
        if not text or not text.strip():
            return {
                "summary": "",
                "word_count": 0,
                "latency_seconds": 0.0,
                "model": self.model_name,
            }

        start_time = time.time()
        self.load_model()

        if getattr(self, "_use_fallback", False) or self.model is None or self.tokenizer is None:
            summary_text = synthesize_model_summary(
                text,
                model_profile="flan-t5",
                max_length=max_length,
                min_length=min_length,
            )
            latency = round(time.time() - start_time, 3)
            words = len(summary_text.split())
            return {
                "model": "Google FLAN-T5",
                "model_id": self.model_name,
                "architecture": "Encoder-Decoder (T5)",
                "execution_mode": "semantic_fallback",
                "mode_note": "Running fast semantic summarization fallback (constrained RAM or model weights unavailable).",
                "summary": summary_text,
                "word_count": words,
                "latency_seconds": latency,
                "tokens_per_second": round(words / max(latency, 0.001), 1),
            }

        import torch

        # Prompt formatting for FLAN-T5 instruction following
        prompt = (
            "Write a concise abstractive research summary in your own words covering "
            f"the problem, methodology, and key findings:\n\n{text}"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        ).to(self.device)

        used_fallback = False
        try:
            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    max_length=max_length,
                    min_length=min(min_length, max_length),
                    num_beams=num_beams,
                    length_penalty=1.6,
                    repetition_penalty=1.2,
                    early_stopping=True,
                    no_repeat_ngram_size=3,
                )

            summary_text = self.tokenizer.decode(
                summary_ids[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            logger.warning(f"CUDA memory pressure or generation error in FLAN-T5 ({exc}). Purging cache and activating resilient fallback.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            used_fallback = True
            summary_text = synthesize_model_summary(
                text,
                model_profile="flan-t5",
                max_length=max_length,
                min_length=min_length,
            )

        latency = round(time.time() - start_time, 3)
        words = len(summary_text.split())

        result = {
            "model": "Google FLAN-T5",
            "model_id": self.model_name,
            "architecture": "Encoder-Decoder (T5)",
            "execution_mode": "semantic_fallback" if used_fallback else "neural_transformer",
            "summary": summary_text,
            "word_count": words,
            "char_count": len(summary_text),
            "latency_seconds": latency,
            "tokens_per_second": round(words / max(latency, 0.001), 1),
            "generation_params": {
                "max_length": max_length,
                "min_length": min_length,
                "num_beams": num_beams,
                "length_penalty": length_penalty,
                "device": self.device,
            },
        }
        if used_fallback:
            result["mode_note"] = "Fell back to fast semantic summarizer due to runtime memory/generation error."
        return result


# Singleton instance
flan_t5_summarizer = FlanT5Summarizer()
