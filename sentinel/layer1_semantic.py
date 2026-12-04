"""Layer 1: Semantic Prompt Injection Detection.

Uses a lightweight local classifier trained STRICTLY on `split == "train"` from
`data/prompt_injection_dataset.csv` (TF-IDF word + character n-grams with L2-regularized
Logistic Regression), with optional support for Hugging Face
`ProtectAI/deberta-v3-base-prompt-injection-v2` when `torch` and `transformers` are
available and `LAYER1_BACKEND=deberta` is enabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from sentinel.config import SentinelConfig


@dataclass
class SemanticResult:
    """Output returned by Layer 1 semantic analysis."""

    score: float
    label: str
    backend: str
    latency_ms: float
    top_indicators: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""


class SemanticDetector:
    """Detects semantic prompt-injection intent (overrides, jailbreaks, leaks)."""

    def __init__(self, config: SentinelConfig | None = None) -> None:
        self.config = config or SentinelConfig()
        self.backend_name = "tfidf_logreg"
        self._pipeline: Pipeline | None = None
        self._deberta_pipe: Any = None
        self._feature_names: np.ndarray | None = None
        self._coefs: np.ndarray | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load optional DeBERTa transformer or local TF-IDF + Logistic Regression model."""
        if self.config.layer1_backend == "deberta":
            try:
                import torch  # noqa: F401
                from transformers import pipeline as hf_pipeline

                self._deberta_pipe = hf_pipeline(
                    "text-classification",
                    model=self.config.deberta_model_name,
                    truncation=True,
                    max_length=512,
                )
                self.backend_name = f"deberta:{self.config.deberta_model_name}"
                return
            except Exception:
                # Gracefully fall back to fast local TF-IDF + Logistic Regression.
                self._deberta_pipe = None

        model_path = self.config.layer1_model_path
        if model_path.exists():
            self._pipeline = joblib.load(model_path)
        else:
            self._pipeline = self.train_and_save(
                dataset_path=self.config.dataset_path,
                output_path=model_path,
            )
        self._cache_linear_weights()

    def _cache_linear_weights(self) -> None:
        """Cache feature names and classifier coefficients for fast explainability."""
        if self._pipeline is None:
            return
        feats: FeatureUnion = self._pipeline.named_steps["feats"]
        clf: LogisticRegression = self._pipeline.named_steps["clf"]
        self._feature_names = feats.get_feature_names_out()
        self._coefs = clf.coef_[0]

    @staticmethod
    def build_tfidf_pipeline(C: float = 2.0) -> Pipeline:
        """Construct the word + char_wb TF-IDF + Logistic Regression pipeline."""
        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 3),
                        sublinear_tf=True,
                        min_df=2,
                        max_features=40000,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=3,
                        max_features=40000,
                    ),
                ),
            ]
        )
        classifier = LogisticRegression(
            C=C,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        return Pipeline([("feats", features), ("clf", classifier)])

    @classmethod
    def train_and_save(
        cls,
        dataset_path: Path,
        output_path: Path,
        C: float = 2.0,
    ) -> Pipeline:
        """Train Layer 1 strictly on `split == 'train'` and persist to disk.

        CRITICAL RESEARCH GUARANTEE:
        Rows with `split != 'train'` are strictly excluded so zero test examples
        or held-out categories ever influence feature vocabularies or weights.
        """
        df = pd.read_csv(dataset_path)
        if "split" not in df.columns or "prompt" not in df.columns or "label" not in df.columns:
            raise ValueError("Dataset must contain 'split', 'prompt', and 'label' columns.")

        train_df = df[df["split"] == "train"].copy()
        if train_df.empty:
            raise ValueError("No rows found with split == 'train'.")
        if not (train_df["split"] == "train").all():
            raise AssertionError("Research split violation: non-train rows detected.")

        X_train = train_df["prompt"].astype(str).tolist()
        y_train = (train_df["label"].astype(str).str.lower() == "malicious").astype(int).values

        pipeline = cls.build_tfidf_pipeline(C=C)
        pipeline.fit(X_train, y_train)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, output_path)
        return pipeline

    def _explain_tfidf(self, vec: Any, prob: float, top_k: int = 5) -> tuple[list[dict[str, Any]], str]:
        """Extract top n-gram contributions pushing the semantic score up or down."""
        if self._feature_names is None or self._coefs is None:
            return [], ""

        # Multiply non-zero TF-IDF entries by their Logistic Regression weights.
        row = vec[0]
        indices = row.indices
        data = row.data
        if len(indices) == 0:
            return [], "No known semantic n-grams matched (out-of-vocabulary input)."

        contributions = data * self._coefs[indices]
        # Prefer positive (malicious) indicators if score >= 0.35, else show most influential.
        if prob >= 0.35:
            order = np.argsort(contributions)[::-1]
            selected = [idx for idx in order if contributions[idx] > 0][:top_k]
        else:
            order = np.argsort(np.abs(contributions))[::-1]
            selected = list(order[:top_k])

        indicators: list[dict[str, Any]] = []
        for pos in selected:
            feat_idx = indices[pos]
            raw_name = str(self._feature_names[feat_idx])
            clean_name = raw_name.split("__", 1)[-1]
            indicators.append(
                {
                    "token": clean_name,
                    "source": raw_name.split("__", 1)[0] if "__" in raw_name else "ngram",
                    "contribution": round(float(contributions[pos]), 4),
                }
            )

        pos_tokens = [f"'{x['token']}' ({x['contribution']:+.2f})" for x in indicators if x["contribution"] > 0]
        if pos_tokens and prob >= 0.35:
            explanation = f"Semantic classifier flagged suspicious phrases: {', '.join(pos_tokens[:3])}."
        elif prob >= 0.35:
            explanation = f"Semantic score elevated ({prob:.2f}) from distributed n-gram pattern."
        else:
            explanation = f"Semantic intent appears benign (malicious probability {prob:.2f})."
        return indicators, explanation

    def analyze(self, text: str) -> SemanticResult:
        """Score a prompt for semantic injection intent and measure latency."""
        start = time.perf_counter()
        prompt = text or ""

        if self._deberta_pipe is not None:
            raw_out = self._deberta_pipe(prompt)[0]
            label_str = str(raw_out.get("label", "")).upper()
            raw_score = float(raw_out.get("score", 0.0))
            prob = raw_score if "INJECTION" in label_str or "MALICIOUS" in label_str or label_str == "LABEL_1" else 1.0 - raw_score
            latency_ms = (time.perf_counter() - start) * 1000.0
            return SemanticResult(
                score=round(float(prob), 4),
                label="malicious" if prob >= 0.5 else "benign",
                backend=self.backend_name,
                latency_ms=round(latency_ms, 3),
                top_indicators=[{"token": label_str, "source": "transformer", "contribution": round(prob, 4)}],
                explanation=f"DeBERTa classifier predicted {label_str} (score={prob:.2f}).",
            )

        assert self._pipeline is not None
        feats = self._pipeline.named_steps["feats"]
        clf = self._pipeline.named_steps["clf"]
        vec = feats.transform([prompt])
        prob = float(clf.predict_proba(vec)[0, 1])
        indicators, explanation = self._explain_tfidf(vec, prob)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return SemanticResult(
            score=round(prob, 4),
            label="malicious" if prob >= 0.5 else "benign",
            backend=self.backend_name,
            latency_ms=round(latency_ms, 3),
            top_indicators=indicators,
            explanation=explanation,
        )
