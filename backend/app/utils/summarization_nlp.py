"""
Statistical & Discourse-Aware Academic Text Summarization Helpers for ResearchS.

Provides zero-bloat LexRank/TF-IDF salience scoring, Maximal Marginal Relevance
(MMR) diversity selection, boilerplate filtering, and lightweight academic clause
compression so constrained-environment synthesis produces concise, non-verbatim,
architecture-differentiated summaries instead of raw opening-sentence slices.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

# Signals for academic discourse roles
_ROLE_PATTERNS: Dict[str, re.Pattern[str]] = {
    "objective": re.compile(
        r"\b(propose|present|introduce|design|address|investigate|formulate|study|explore|tackle|novel)\b",
        re.I,
    ),
    "method": re.compile(
        r"\b(architecture|method|mechanism|model|framework|algorithm|encoder|decoder|attention|layer|pipeline|training|loss|retrieval|chunk)\b",
        re.I,
    ),
    "result": re.compile(
        r"\b(achieve|outperform|improve|demonstrate|show|evaluate|experiment|benchmark|accuracy|bleu|rouge|f1|latency|score|result|surpass)\b|\d+(?:\.\d+)?%",
        re.I,
    ),
    "conclusion": re.compile(
        r"\b(conclude|enable|finding|significant|effectively|overall|future|generalize|scalab\w*)\b",
        re.I,
    ),
}

# Non-content academic boilerplate to exclude from summaries & QA
_BOILERPLATE_PAT = re.compile(
    r"^(?:researchs\s+benchmark\s+publication|arxiv\s+pre-?print|authors?:|published:|abstract(?:\s*&\s*key\s+methodology)?:?|introduction:?|figure\s+\d+:|table\s+\d+:)",
    re.I,
)

# Rhetorical filler phrases to tighten during clause compression
_FILLER_REWRITES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*In this paper,\s*we\s+explore\s+", re.I), "This work examines "),
    (re.compile(r"^\s*In this paper,\s*we\s+focus\s+on\s+", re.I), "This work focuses on "),
    (re.compile(r"^\s*In this paper,\s*we\s+", re.I), "The authors "),
    (re.compile(r"^\s*We\s+propose\s+a\s+new\s+simple\s+", re.I), "This paper introduces a "),
    (re.compile(r"^\s*We\s+propose\s+", re.I), "The authors introduce "),
    (re.compile(r"^\s*We\s+present\s+", re.I), "The study presents "),
    (re.compile(r"^\s*We\s+introduce\s+", re.I), "This work introduces "),
    (re.compile(r"^\s*Furthermore,\s*", re.I), ""),
    (re.compile(r"^\s*Moreover,\s*", re.I), ""),
    (re.compile(r"^\s*Additionally,\s*", re.I), ""),
    (re.compile(r"^\s*In addition,\s*", re.I), ""),
    (re.compile(r"^\s*However,\s*", re.I), "However, "),
    (re.compile(r"\b(?:is|are)\s+designed\s+to\s+", re.I), ""),
    (re.compile(r"\s*\((?:e\.g\.|i\.e\.|see\s+(?:fig|table|sec|section)\.?|appendix)[^)]{0,80}\)", re.I), ""),
]


def is_content_sentence(sentence: str) -> bool:
    """Returns True if sentence carries substantive scientific prose rather than header noise."""
    s = sentence.strip()
    if len(s) < 28 or len(s.split()) < 6:
        return False
    if _BOILERPLATE_PAT.search(s):
        return False
    alpha_chars = sum(c.isalpha() for c in s)
    return alpha_chars >= max(15, int(len(s) * 0.45))


def extract_clean_sentences(text: str) -> List[str]:
    """Splits text into deduplicated substantive academic sentences."""
    if not text or not text.strip():
        return []

    # Strip header prefixes that appear glued to the start of a sentence (e.g. "Authors: ... | Published: ... Abstract ...")
    lines = [ln.strip() for ln in re.split(r"\n+", text) if ln.strip()]
    filtered_lines = [ln for ln in lines if not _BOILERPLATE_PAT.match(ln)]
    body = " ".join(filtered_lines) if filtered_lines else text

    raw_sentences = re.split(r"(?<=[.!?])\s+", body)
    seen: set[str] = set()
    cleaned: List[str] = []
    for idx, raw in enumerate(raw_sentences):
        sent = re.sub(r"\s+", " ", raw).strip()
        # Only strip glued header/abstract preambles from the opening sentence (never mid-paper prose)
        if idx == 0:
            sent = re.sub(
                r"^.{0,500}?\b(?:Abstract(?:\s*(?:&|and)\s*(?:Introduction|Key\s+Methodology))?|Key\s+Methodology)\s*:\s*",
                "",
                sent,
                flags=re.I,
            ).strip()
            sent = re.sub(
                r"^(?:arXiv\s+Pre-?print:.*?(?:Recent|\d{4}-\d{2}-\d{2})\s*)",
                "",
                sent,
                flags=re.I,
            ).strip()
            sent = re.sub(r"^(?:\d+\.\s*)?Introduction\s*[:.]?\s+", "", sent, flags=re.I).strip()
        if not is_content_sentence(sent):
            continue
        key = sent.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(sent)
    return cleaned


def classify_sentence_roles(sentence: str) -> Dict[str, bool]:
    """Identifies which academic discourse roles a sentence expresses."""
    return {role: bool(pat.search(sentence)) for role, pat in _ROLE_PATTERNS.items()}


def compress_academic_sentence(sentence: str, max_words: int = 34) -> str:
    """Tightens rhetorical filler & parenthetical noise for concise abstractive-style synthesis."""
    out = sentence.strip()
    for pat, repl in _FILLER_REWRITES:
        out = pat.sub(repl, out).strip()

    # Capitalize first letter if stripped prefix lowered/removed start
    if out and out[0].islower():
        out = out[0].upper() + out[1:]

    # Trim trailing overly long subordinate tail if exceeding max_words, keeping complete clause
    words = out.split()
    if len(words) > max_words:
        # Try cutting cleanly at an earlier comma/semicolon clause boundary near target budget
        clauses = re.split(r",\s+|;\s+", out)
        rebuilt: List[str] = []
        w_count = 0
        for clause in clauses:
            cw = len(clause.split())
            if w_count + cw <= max_words or not rebuilt:
                rebuilt.append(clause)
                w_count += cw
            else:
                break
        out = ", ".join(rebuilt).rstrip(" ,;:") + "."

    out = re.sub(r"\s+", " ", out).strip()
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _score_sentences_tfidf_mmr(
    sentences: Sequence[str],
    target_count: int,
    role_weights: Dict[str, float],
    diversity_lambda: float = 0.72,
    section_balanced: bool = False,
) -> List[int]:
    """Ranks sentence indices using TF-IDF centroid/LexRank centrality, discourse weights, and MMR."""
    n = len(sentences)
    if n == 0:
        return []
    if n <= target_count:
        return list(range(n))

    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(sentences)
        sim_matrix = cosine_similarity(mat)
        centroid_arr = np.asarray(mat.mean(axis=0)).reshape(1, -1)
        doc_sims = cosine_similarity(mat, centroid_arr).flatten()
        lexrank_scores = sim_matrix.mean(axis=1)
    except Exception:
        sim_matrix = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        doc_sims = [max(0.1, 1.0 - (i / max(1, n))) for i in range(n)]
        lexrank_scores = doc_sims

    base_scores: List[float] = []
    for idx, sent in enumerate(sentences):
        roles = classify_sentence_roles(sent)
        discourse_bonus = sum(role_weights.get(r, 0.0) for r, active in roles.items() if active)
        has_quant = bool(re.search(r"\d+(?:\.\d+)?%|\b(?:bleu|rouge|f1|accuracy)\b", sent, re.I))
        quant_bonus = 0.28 if (has_quant and role_weights.get("result", 0.0) >= 0.2) else (0.12 if has_quant else 0.0)
        pos_bonus = 0.08 if idx == 0 else (0.06 if idx == n - 1 else 0.03)
        length_words = len(sent.split())
        len_bonus = 0.06 if 12 <= length_words <= 36 else 0.0
        score = float(0.42 * doc_sims[idx] + 0.26 * lexrank_scores[idx] + discourse_bonus + quant_bonus + pos_bonus + len_bonus)
        base_scores.append(score)

    selected: List[int] = []
    remaining = set(range(n))

    if section_balanced and target_count >= 3 and n >= 4:
        # Ensure early, middle, and late sections of long documents are all represented
        bands = [
            range(0, max(1, n // 3)),
            range(max(1, n // 3), max(2, (2 * n) // 3)),
            range(max(2, (2 * n) // 3), n),
        ]
        for band in bands:
            band_candidates = [i for i in band if i in remaining]
            if band_candidates and len(selected) < target_count:
                best = max(band_candidates, key=lambda i: base_scores[i])
                selected.append(best)
                remaining.remove(best)

    while len(selected) < target_count and remaining:
        if not selected:
            best_idx = max(remaining, key=lambda i: base_scores[i])
        else:
            best_idx = max(
                remaining,
                key=lambda i: diversity_lambda * base_scores[i]
                - (1.0 - diversity_lambda) * max(float(sim_matrix[i][j]) for j in selected),
            )
        selected.append(best_idx)
        remaining.remove(best_idx)

    return sorted(selected)


def _trim_to_word_budget(sentences: List[str], min_words: int, max_words: int) -> str:
    """Packs compressed sentences cleanly within the word budget without cutting mid-sentence."""
    chosen: List[str] = []
    total = 0
    for s in sentences:
        sw = len(s.split())
        if chosen and total + sw > max_words and total >= min_words:
            break
        chosen.append(s)
        total += sw
    return " ".join(chosen).strip()


def synthesize_model_summary(
    text: str,
    model_profile: str,
    max_length: int = 160,
    min_length: int = 40,
) -> str:
    """
    Generates an architecture-specific, compressed, non-verbatim academic summary.

    Profiles:
      - 'flan-t5': Concise problem-method-outcome synthesis (~45-85 words).
      - 'bart': Cohesive abstractive narrative prioritizing thesis + empirical findings (~70-125 words).
      - 'long-t5': Section-balanced multi-band synthesis covering full context (~95-165 words).
    """
    sentences = extract_clean_sentences(text)
    if not sentences:
        # Minimal clean sentence fallback if input had no standard punctuation
        words = re.sub(r"\s+", " ", text or "").strip().split()
        return " ".join(words[: min(len(words), max(30, max_length // 2))])

    profile = model_profile.lower().strip()
    max_words = max(35, round(max_length * 0.72))
    min_words = max(20, min(round(min_length * 0.7), max_words - 10))

    if profile == "flan-t5":
        # Concise instruction-focused distillation prioritizing core method & quantitative outcome
        role_weights = {"objective": 0.28, "method": 0.20, "result": 0.28, "conclusion": 0.06}
        target_count = min(len(sentences), 3)
        idxs = _score_sentences_tfidf_mmr(sentences, target_count, role_weights, diversity_lambda=0.62)
        compressed = [compress_academic_sentence(sentences[i], max_words=24) for i in idxs]
        if len(compressed) >= 2:
            return _trim_to_word_budget(compressed, min_words=min_words, max_words=min(max_words, 72))
        return compressed[0]

    if profile == "bart":
        role_weights = {"objective": 0.18, "method": 0.20, "result": 0.24, "conclusion": 0.16}
        target_count = min(len(sentences), 4)
        idxs = _score_sentences_tfidf_mmr(sentences, target_count, role_weights, diversity_lambda=0.72)
        skip_prefix = (
            "specifically,", "architecturally,", "the method", "empirically,",
            "experimentally,", "overall,", "however,", "notably,", "collectively,",
            "the model", "these results", "our", "this ",
        )
        narrative: List[str] = []
        used_empirical_prefix = False
        for pos, i in enumerate(idxs):
            comp = compress_academic_sentence(sentences[i], max_words=32)
            roles = classify_sentence_roles(sentences[i])
            low = comp.lower()
            if pos == 1 and roles.get("method") and not low.startswith(skip_prefix):
                comp = f"Specifically, {comp[0].lower()}{comp[1:]}"
            elif pos >= 2 and not used_empirical_prefix and roles.get("result") and not low.startswith(skip_prefix):
                comp = f"Empirically, {comp[0].lower()}{comp[1:]}"
                used_empirical_prefix = True
            narrative.append(comp)
        return _trim_to_word_budget(narrative, min_words=min_words, max_words=min(max_words, 120))

    # Default / 'long-t5': broad multi-section synthesis across full context
    role_weights = {"objective": 0.14, "method": 0.20, "result": 0.18, "conclusion": 0.22}
    target_count = min(len(sentences), 5)
    idxs = _score_sentences_tfidf_mmr(
        sentences,
        target_count,
        role_weights,
        diversity_lambda=0.68,
        section_balanced=True,
    )
    extended: List[str] = []
    for pos, i in enumerate(idxs):
        comp = compress_academic_sentence(sentences[i], max_words=34)
        roles = classify_sentence_roles(sentences[i])
        if pos == len(idxs) - 1 and len(idxs) >= 3 and roles.get("conclusion") and not comp.lower().startswith("overall"):
            comp = f"Overall, {comp[0].lower()}{comp[1:]}"
        extended.append(comp)
    return _trim_to_word_budget(extended, min_words=min_words, max_words=max(max_words, 110))
