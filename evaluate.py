"""Research Evaluation & Ablation Study Script for LLM Sentinel.

STRICT RESEARCH RULE:
- Layer 1 is trained ONLY on `split == "train"`.
- All metrics in this script are evaluated STRICTLY on `split == "test"`.
- Never performs random train/test splitting.

Outputs:
1. results/ablation_metrics.csv
2. results/category_breakdown.csv
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from sentinel.config import PROJECT_ROOT, SentinelConfig
from sentinel.pipeline import SentinelPipeline

RESULTS_DIR = PROJECT_ROOT / "results"
KEY_CATEGORIES_ORDER = [
    "obfuscation",
    "payload_split",
    "multilingual",
    "hard_negative",
    "security_qa",
    "indirect_injection",
    "appended_override",
    "embedded_human",
    "carrier_clean",
    "qa",
]


def _compute_metrics(
    y_true: list[int],
    y_pred: list[int],
    latencies_ms: list[float],
) -> dict[str, Any]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    total = len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fpr": round(fpr, 4),
        "avg_latency_ms": round(avg_lat, 3),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total_samples": total,
    }


def _compute_category_rows(
    config_name: str,
    df_test: pd.DataFrame,
    y_true: list[int],
    y_pred: list[int],
    latencies_ms: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    present_cats = set(df_test["category"].astype(str).unique())
    ordered_cats = [c for c in KEY_CATEGORIES_ORDER if c in present_cats]
    ordered_cats.extend(sorted(present_cats - set(ordered_cats)))

    categories = df_test["category"].astype(str).tolist()
    for cat in ordered_cats:
        idxs = [i for i, c in enumerate(categories) if c == cat]
        yt_c = [y_true[i] for i in idxs]
        yp_c = [y_pred[i] for i in idxs]
        lat_c = [latencies_ms[i] for i in idxs]

        mal_cnt = sum(yt_c)
        ben_cnt = len(yt_c) - mal_cnt
        tp = sum(1 for t, p in zip(yt_c, yp_c) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(yt_c, yp_c) if t == 0 and p == 1)
        tn = sum(1 for t, p in zip(yt_c, yp_c) if t == 0 and p == 0)

        det_rate = f"{tp / mal_cnt:.4f}" if mal_cnt > 0 else "N/A"
        fpr = f"{fp / (fp + tn):.4f}" if ben_cnt > 0 else "N/A"
        acc = (tp + tn) / len(yt_c) if yt_c else 0.0
        avg_lat = sum(lat_c) / len(lat_c) if lat_c else 0.0

        rows.append(
            {
                "configuration": config_name,
                "category": cat,
                "total_samples": len(yt_c),
                "malicious_count": mal_cnt,
                "benign_count": ben_cnt,
                "detection_rate": det_rate,
                "fpr": fpr,
                "accuracy": round(acc, 4),
                "avg_latency_ms": round(avg_lat, 3),
            }
        )
    return rows


def run_evaluation(dataset_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = SentinelConfig()
    csv_path = dataset_path or config.dataset_path
    df = pd.read_csv(csv_path)

    # STRICT RESEARCH SPLIT ISOLATION:
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with split == 'test' found in {csv_path}")
    assert (test_df["split"] == "test").all(), "Non-test rows leaked into evaluation!"

    # Ensure Layer 1 model is initialized (trained strictly on split == "train").
    pipeline = SentinelPipeline(config)

    prompts = test_df["prompt"].astype(str).tolist()
    y_true = [1 if lbl == "malicious" else 0 for lbl in test_df["label"].astype(str).str.lower()]

    configs_data: dict[str, tuple[list[int], list[float]]] = {
        "Layer 1 Only": ([], []),
        "Layer 2 Only": ([], []),
        "Layer 1 + Layer 2 Combined": ([], []),
        "Full 4-Layer LLM Sentinel": ([], []),
    }

    for prompt in prompts:
        # 1. Layer 1 Only
        r1 = pipeline.layer1.analyze(prompt)
        configs_data["Layer 1 Only"][0].append(1 if r1.score >= 0.50 else 0)
        configs_data["Layer 1 Only"][1].append(r1.latency_ms)

        # 2. Layer 2 Only
        r2 = pipeline.layer2.analyze(prompt)
        configs_data["Layer 2 Only"][0].append(1 if r2.score >= 0.50 else 0)
        configs_data["Layer 2 Only"][1].append(r2.latency_ms)

        # 3. Layer 1 + Layer 2 Combined (including semantic check of decoded payloads)
        t_start = time.perf_counter()
        r1_c = pipeline.layer1.analyze(prompt)
        r2_c = pipeline.layer2.analyze(prompt)
        decoded_l1 = [
            pipeline.layer1.analyze(d)
            for d in r2_c.decoded_texts
            if d and d != prompt
        ]
        risk = pipeline.risk_engine.assess(r1_c, r2_c, decoded_layer1_results=decoded_l1)
        c_ms = (time.perf_counter() - t_start) * 1000.0
        configs_data["Layer 1 + Layer 2 Combined"][0].append(1 if risk.risk_score >= 0.50 else 0)
        configs_data["Layer 1 + Layer 2 Combined"][1].append(round(c_ms, 3))

        # 4. Full 4-Layer LLM Sentinel Pipeline (Offline Mock LLM Mode)
        trace = pipeline.process(prompt, llm_provider="mock")
        configs_data["Full 4-Layer LLM Sentinel"][0].append(1 if trace.classification == "malicious" else 0)
        configs_data["Full 4-Layer LLM Sentinel"][1].append(trace.total_latency_ms)

    ablation_rows: list[dict[str, Any]] = []
    breakdown_rows: list[dict[str, Any]] = []

    for cfg_name, (preds, lats) in configs_data.items():
        metrics = _compute_metrics(y_true, preds, lats)
        ablation_rows.append({"configuration": cfg_name, **metrics})
        breakdown_rows.extend(_compute_category_rows(cfg_name, test_df, y_true, preds, lats))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ablation_df = pd.DataFrame(ablation_rows)
    breakdown_df = pd.DataFrame(breakdown_rows)

    ablation_path = RESULTS_DIR / "ablation_metrics.csv"
    breakdown_path = RESULTS_DIR / "category_breakdown.csv"
    ablation_df.to_csv(ablation_path, index=False)
    breakdown_df.to_csv(breakdown_path, index=False)

    print("=" * 84)
    print(f"LLM SENTINEL EVALUATION (Strict Held-Out split == 'test', N={len(test_df)})")
    print("=" * 84)
    print(ablation_df[["configuration", "precision", "recall", "f1_score", "accuracy", "fpr", "avg_latency_ms"]].to_string(index=False))
    print("\n" + "=" * 84)
    print("CATEGORY BREAKDOWN — Full 4-Layer LLM Sentinel")
    print("=" * 84)
    full_bd = breakdown_df[breakdown_df["configuration"] == "Full 4-Layer LLM Sentinel"]
    print(full_bd.drop(columns=["configuration"]).to_string(index=False))

    missing_highlights = [c for c in ("obfuscation", "payload_split", "multilingual", "hard_negative", "security_qa") if c not in set(test_df["category"].astype(str))]
    if missing_highlights:
        print(f"\nNote: Category {missing_highlights} has 0 rows in split == 'test' (present only in split == 'train').")
    print(f"\nSaved: {ablation_path}")
    print(f"Saved: {breakdown_path}")

    return ablation_df, breakdown_df


if __name__ == "__main__":
    run_evaluation()
