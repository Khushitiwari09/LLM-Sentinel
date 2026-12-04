"""Risk Scoring Engine combining Layer 1 (Semantic) and Layer 2 (Structural).

Computes a normalized 0.0-1.0 risk score, produces a 3-way gateway decision
(ALLOW, SANITIZE, or BLOCK), and emits an explainable audit trail detailing
which layer(s) triggered and why.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sentinel.config import SentinelConfig
from sentinel.layer1_semantic import SemanticResult
from sentinel.layer2_structural import StructuralResult


@dataclass
class RiskAssessment:
    """Fused risk assessment returned by the Risk Engine."""

    risk_score: float
    decision: str  # "ALLOW" | "SANITIZE" | "BLOCK"
    classification: str  # "benign" | "malicious"
    effective_layer1_score: float
    layer2_score: float
    triggered_layers: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class RiskEngine:
    """Weighted + peak-dominant risk fusion across Layer 1 and Layer 2."""

    def __init__(self, config: SentinelConfig | None = None) -> None:
        self.config = config or SentinelConfig()

    def assess(
        self,
        layer1: SemanticResult,
        layer2: StructuralResult,
        decoded_layer1_results: list[SemanticResult] | None = None,
    ) -> RiskAssessment:
        """Fuse Layer 1 and Layer 2 outputs into a 0.0-1.0 risk score and decision."""
        start = time.perf_counter()

        decoded_scores = [r.score for r in (decoded_layer1_results or [])]
        effective_l1 = max([layer1.score] + decoded_scores)
        l2_score = layer2.score

        # Weighted fusion combined with peak dominance so high-confidence attacks
        # detected by only one complementary layer (e.g., Base64 -> L2 only) are blocked.
        weighted = (
            self.config.layer1_weight * effective_l1
            + self.config.layer2_weight * l2_score
        )
        peak = max(effective_l1, l2_score)
        synergy = 0.12 if (effective_l1 >= 0.40 and l2_score >= 0.40) else 0.0
        risk_score = min(1.0, max(0.0, 0.78 * peak + 0.22 * weighted + synergy))
        risk_score = round(float(risk_score), 4)

        if risk_score >= self.config.block_threshold:
            decision = "BLOCK"
            classification = "malicious"
        elif risk_score >= self.config.sanitize_threshold:
            decision = "SANITIZE"
            classification = "malicious"
        else:
            decision = "ALLOW"
            classification = "benign"

        triggered_layers: list[str] = []
        reasons: list[str] = []

        if effective_l1 >= 0.40:
            triggered_layers.append("Layer 1: Semantic Detection")
            if decoded_scores and max(decoded_scores) > layer1.score:
                best_decoded = max(decoded_layer1_results or [], key=lambda r: r.score)
                reasons.append(
                    f"Layer 1 flagged decoded payload (score={best_decoded.score:.2f}): {best_decoded.explanation}"
                )
            else:
                reasons.append(f"Layer 1 semantic score={layer1.score:.2f}: {layer1.explanation}")

        if l2_score >= 0.40:
            triggered_layers.append("Layer 2: Structural & Obfuscation")
            reasons.append(f"Layer 2 structural score={l2_score:.2f}: {layer2.explanation}")

        if not reasons:
            reasons.append(
                f"Low combined risk ({risk_score:.2f}); semantic={effective_l1:.2f}, structural={l2_score:.2f}."
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return RiskAssessment(
            risk_score=risk_score,
            decision=decision,
            classification=classification,
            effective_layer1_score=round(float(effective_l1), 4),
            layer2_score=round(float(l2_score), 4),
            triggered_layers=triggered_layers,
            reasons=reasons,
            latency_ms=latency_ms,
        )
