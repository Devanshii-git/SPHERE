"""
summarizer.py — Improved Abstractive Requirement Summarization
================================================================
Fixed issues:
  • Dynamic max_length based on input length (fixes "max_length too high" warning)
  • Better cluster-level summarization with context
  • Handles short inputs without unnecessary summarization calls

Uses T5-small (default) or BART for abstractive summarization.
"""

from typing import Any
import os
import re

from transformers import pipeline as hf_pipeline

_GEO_DRIFT_PATTERN = re.compile(
    r"(?<!\w)(u\.s\.a\.|u\.s\.|united\s+states|usa|u\.k\.|united\s+kingdom|china|india|canada|australia|russia|japan)(?!\w)",
    re.IGNORECASE,
)
_EU_SOURCE_PATTERN = re.compile(
    r"(?<!\w)(european\s+union|europe|eu|member\s+states)(?!\w)",
    re.IGNORECASE,
)


AVAILABLE_MODELS = {
    "bart": "facebook/bart-large-cnn",
    "t5-small": "t5-small",
    "t5-base": "t5-base",
}

DEFAULT_MODEL = "t5-small"


class RequirementSummarizer:
    """
    Summarize clusters of requirement sentences into a single statement.
    Uses dynamic max_length to avoid warnings and improve output quality.
    """

    def __init__(
        self,
        model_key: str = DEFAULT_MODEL,
        max_input_length: int = 512,
    ):
        local_civic_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_t5_civic")
        if model_key == DEFAULT_MODEL and os.path.isdir(local_civic_dir):
            model_name = local_civic_dir
        else:
            model_name = AVAILABLE_MODELS.get(model_key, model_key)
        print(f"[Summarizer] Loading model: {model_name} …")
        import torch
        device_id = 0 if torch.cuda.is_available() else -1
        self.summarizer = hf_pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name,
            device=device_id
        )
        self.max_input_length = max_input_length
        self.model_key = model_key
        print("[Summarizer] Ready.")

    def _compute_dynamic_lengths(self, text: str) -> tuple[int, int]:
        """
        Compute dynamic max/min summary lengths based on input length.

        This fixes the 'max_length is set to X, but input_length is only Y'
        warning by ensuring max_length <= input_length.

        Rules:
          • max_length = min(80, input_token_count)
          • min_length = min(10, max_length - 1)
        """
        # Rough token count estimate (words ≈ tokens for English)
        word_count = len(text.split())

        # Ensure max_length does not exceed input length
        max_length = min(80, max(15, word_count))
        min_length = min(10, max_length - 1)

        return max_length, min_length

    def summarize(self, sentences: list[str]) -> str:
        """
        Summarize a list of related requirement sentences.

        For short/single sentences, returns as-is without model call.
        For longer inputs, uses dynamic length calculation.
        """
        if not sentences:
            return ""

        # For single short sentences, return as-is
        if len(sentences) == 1 and len(sentences[0].split()) <= 20:
            return sentences[0]

        # Truncate to first 500 words to prevent O(N^2) explosion in attention
        sentences_text = " ".join(sentences)
        words = sentences_text.split()
        if len(words) > 500:
            sentences_text = " ".join(words[:500])

        combined = sentences_text

        # For very short combined text, return as-is
        if len(combined.split()) <= 20:
            return combined

        # Add task prefix for T5 models
        input_text = combined
        if "t5" in self.model_key.lower():
            input_text = "summarize: " + combined

        # Compute dynamic lengths based on actual input
        max_length, min_length = self._compute_dynamic_lengths(combined)

        # Generate summary
        result = self.summarizer(
            input_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )

        summary = result[0]["summary_text"].strip()
        return self._verify_and_repair_summary(summary, sentences)

    @staticmethod
    def _verify_and_repair_summary(summary: str, source_sentences: list[str]) -> str:
        """
        Reject or ground hallucinated geographic entities introduced by compact
        abstractive summarizers (e.g., T5-small drifting 'European Union' -> 'the u.s.').
        """
        if not summary:
            return source_sentences[0] if source_sentences else ""

        src_text = " ".join(source_sentences)
        src_lower = src_text.lower()

        for m in _GEO_DRIFT_PATTERN.finditer(summary):
            term = m.group(0).lower()
            grounded = term in src_lower
            if term in {"u.s.", "u.s.a.", "usa", "united states"} and any(
                k in src_lower for k in ("u.s.", "u.s.a.", "usa", "united states")
            ):
                grounded = True
            elif term in {"u.k.", "united kingdom"} and any(
                k in src_lower for k in ("u.k.", "united kingdom", "britain")
            ):
                grounded = True

            if not grounded:
                # Replace ungrounded US drift with EU when EU/Europe is in the source
                if term in {"u.s.", "u.s.a.", "usa", "united states"} and _EU_SOURCE_PATTERN.search(src_text):
                    if "the " + m.group(0).lower() in summary.lower():
                        repaired = re.sub(r"\bthe\s+" + re.escape(m.group(0)), "the EU", summary, flags=re.IGNORECASE)
                    else:
                        repaired = re.sub(re.escape(m.group(0)), "the EU", summary, flags=re.IGNORECASE)
                    if not _GEO_DRIFT_PATTERN.search(repaired):
                        return repaired
                # Grounded extractive fallback: pick representative concise source sentence
                best = min(
                    (s.strip() for s in source_sentences if s.strip()),
                    key=lambda s: abs(len(s.split()) - 28),
                    default=summary,
                )
                return best

        return summary

    def summarize_clusters(
        self,
        clusters: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Add a summary to each cluster of requirements."""
        for cluster in clusters:
            sentences = [r["sentence"] for r in cluster["requirements"]]
            cluster["cluster_summary"] = self.summarize(sentences)

        return clusters
