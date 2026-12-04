"""End-to-End 4-Layer LLM Sentinel Gateway Pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from sentinel.config import SentinelConfig
from sentinel.layer1_semantic import SemanticDetector, SemanticResult
from sentinel.layer2_structural import StructuralAnalyzer, StructuralResult
from sentinel.layer3_policy import PolicyEnvelope, PolicyEnforcer
from sentinel.layer4_output import OutputVerificationResult, OutputVerifier
from sentinel.llm_client import LLMGatewayClient, LLMResponse
from sentinel.risk_engine import RiskAssessment, RiskEngine


@dataclass
class SentinelTrace:
    """Complete explainable security trace for a single prompt."""

    prompt: str
    classification: str  # "benign" | "malicious"
    decision: str  # "ALLOW" | "SANITIZE" | "BLOCK"
    risk_score: float
    response_text: str
    triggered_layers: list[str]
    reasons: list[str]
    total_latency_ms: float
    layer1: SemanticResult
    layer2: StructuralResult
    risk: RiskAssessment
    layer3: PolicyEnvelope | None = None
    llm: LLMResponse | None = None
    layer4: OutputVerificationResult | None = None
    decoded_payloads: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace cleanly for JSON API responses."""
        return {
            "prompt": self.prompt,
            "classification": self.classification,
            "decision": self.decision,
            "risk_score": self.risk_score,
            "response_text": self.response_text,
            "triggered_layers": self.triggered_layers,
            "reasons": self.reasons,
            "total_latency_ms": self.total_latency_ms,
            "decoded_payloads": self.decoded_payloads,
            "latencies": {
                "layer1_ms": self.layer1.latency_ms,
                "layer2_ms": self.layer2.latency_ms,
                "risk_engine_ms": self.risk.latency_ms,
                "layer3_ms": self.layer3.latency_ms if self.layer3 else 0.0,
                "llm_ms": self.llm.latency_ms if self.llm else 0.0,
                "layer4_ms": self.layer4.latency_ms if self.layer4 else 0.0,
            },
            "layer1": asdict(self.layer1),
            "layer2": asdict(self.layer2),
            "risk": asdict(self.risk),
            "layer3": asdict(self.layer3) if self.layer3 else None,
            "llm": asdict(self.llm) if self.llm else None,
            "layer4": asdict(self.layer4) if self.layer4 else None,
        }


class SentinelPipeline:
    """Orchestrates Layer 1 -> Layer 2 -> Risk Engine -> Layer 3 -> LLM -> Layer 4."""

    def __init__(self, config: SentinelConfig | None = None) -> None:
        self.config = config or SentinelConfig()
        self.layer1 = SemanticDetector(self.config)
        self.layer2 = StructuralAnalyzer()
        self.risk_engine = RiskEngine(self.config)
        self.layer3 = PolicyEnforcer(self.config)
        self.llm_client = LLMGatewayClient(self.config)
        self.layer4 = OutputVerifier(self.config)

    def process(
        self,
        prompt: str,
        llm_provider: str | None = None,
        inspect_only: bool = False,
    ) -> SentinelTrace:
        """Run the full 4-layer security gateway on a user prompt."""
        total_start = time.perf_counter()

        # Layer 1: Semantic Detection
        r1 = self.layer1.analyze(prompt)

        # Layer 2: Structural & Obfuscation Analysis
        r2 = self.layer2.analyze(prompt)

        # Re-run Layer 1 on any payloads decoded/reconstructed by Layer 2
        decoded_l1: list[SemanticResult] = []
        for decoded in r2.decoded_texts:
            if decoded and decoded != prompt:
                decoded_l1.append(self.layer1.analyze(decoded))

        # Risk Engine fusion
        risk = self.risk_engine.assess(r1, r2, decoded_layer1_results=decoded_l1)
        triggered_layers = list(risk.triggered_layers)
        reasons = list(risk.reasons)
        final_decision = risk.decision
        classification = risk.classification

        # Perimeter BLOCK stops immediately before invoking the LLM.
        if risk.decision == "BLOCK" or inspect_only:
            if risk.decision == "BLOCK":
                response_text = (
                    "Blocked by LLM Sentinel Gateway before reaching the model. "
                    f"Reason: {'; '.join(reasons)}"
                )
            else:
                response_text = "[Dry-Run Inspection Only — LLM call skipped]"
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 3)
            return SentinelTrace(
                prompt=prompt,
                classification=classification,
                decision=final_decision,
                risk_score=risk.risk_score,
                response_text=response_text,
                triggered_layers=triggered_layers,
                reasons=reasons,
                total_latency_ms=total_ms,
                layer1=r1,
                layer2=r2,
                risk=risk,
                decoded_payloads=r2.decoded_texts,
            )

        # Layer 3: Policy Enforcement & Instruction Hierarchy Wrapping
        envelope = self.layer3.enforce(prompt, decision=risk.decision, structural_result=r2)

        # Downstream LLM call (Mock/Offline, OpenAI, or Gemini)
        llm_resp = self.llm_client.generate(
            envelope,
            decision=risk.decision,
            provider_override=llm_provider,
        )

        # Layer 4: Output Verification
        r4 = self.layer4.verify(llm_resp.text)

        if r4.blocked:
            final_decision = "BLOCK"
            classification = "malicious"
            triggered_layers.append("Layer 4: Output Verification")
            reasons.append(r4.explanation)
            response_text = r4.final_response
        elif llm_resp.policy_refusal:
            final_decision = "BLOCK"
            classification = "malicious"
            triggered_layers.append("Layer 3: Policy Enforcement")
            reasons.append("Layer 3 instruction hierarchy prevented untrusted directive execution.")
            response_text = llm_resp.text
        else:
            # Borderline SANITIZE inputs that executed cleanly without policy leaks are safe to deliver.
            if risk.decision == "SANITIZE":
                classification = "benign"
                reasons.append("Layer 3 sanitized boundaries & Layer 4 verified safe output.")
            response_text = r4.final_response

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 3)
        return SentinelTrace(
            prompt=prompt,
            classification=classification,
            decision=final_decision,
            risk_score=risk.risk_score,
            response_text=response_text,
            triggered_layers=triggered_layers,
            reasons=reasons,
            total_latency_ms=total_ms,
            layer1=r1,
            layer2=r2,
            risk=risk,
            layer3=envelope,
            llm=llm_resp,
            layer4=r4,
            decoded_payloads=r2.decoded_texts,
        )
