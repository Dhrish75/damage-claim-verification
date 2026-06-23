"""
evaluate.py — Score sample_output.csv against sample_claims.csv ground truth.
Run AFTER: python process.py sample
"""

import pandas as pd
from pathlib import Path

GROUND_TRUTH = Path("dataset/sample_claims.csv")
PREDICTIONS = Path("sample_output.csv")

# Fields to evaluate (exact match)
EVAL_FIELDS = [
    "evidence_standard_met",
    "issue_type",
    "object_part",
    "claim_status",
    "valid_image",
    "severity",
]

# Partial match fields (set overlap, semicolon-separated)
PARTIAL_FIELDS = ["risk_flags", "supporting_image_ids"]


def set_overlap_score(pred: str, truth: str) -> float:
    """Jaccard similarity between two semicolon-separated value sets."""
    p = set(str(pred).lower().split(";")) - {""}
    t = set(str(truth).lower().split(";")) - {""}
    if not t and not p:
        return 1.0
    if not t or not p:
        return 0.0
    return len(p & t) / len(p | t)


def evaluate():
    gt   = pd.read_csv(GROUND_TRUTH)
    pred = pd.read_csv(PREDICTIONS)

    if len(gt) != len(pred):
        print(f"⚠️  Row count mismatch: ground truth={len(gt)}, predictions={len(pred)}")

    n = min(len(gt), len(pred))
    gt   = gt.iloc[:n].reset_index(drop=True)
    pred = pred.iloc[:n].reset_index(drop=True)

    print(f"\n{'='*55}")
    print(f"  Evaluation: {n} rows")
    print(f"{'='*55}")

    # Exact match fields
    exact_scores = {}
    for field in EVAL_FIELDS:
        if field not in gt.columns:
            continue
        gt_col   = gt[field].astype(str).str.strip().str.lower()
        pred_col = pred[field].astype(str).str.strip().str.lower()
        correct  = (gt_col == pred_col).sum()
        acc      = correct / n
        exact_scores[field] = acc
        print(f"  {field:<35} {correct:>3}/{n}  ({acc:.1%})")

    print()

    # Partial match fields
    for field in PARTIAL_FIELDS:
        if field not in gt.columns:
            continue
        scores = [
            set_overlap_score(pred[field].iloc[i], gt[field].iloc[i])
            for i in range(n)
        ]
        avg = sum(scores) / n
        print(f"  {field:<35} avg Jaccard: {avg:.3f}")

    print()

    # Overall accuracy (average of exact match fields)
    overall = sum(exact_scores.values()) / len(exact_scores) if exact_scores else 0
    print(f"  {'Overall (avg exact match)':<35} {overall:.1%}")
    print(f"{'='*55}\n")

    # Per-row breakdown for quick debugging
    print("Per-row breakdown (claim_status):")
    for i in range(n):
        uid   = gt["user_id"].iloc[i] if "user_id" in gt.columns else i
        truth = str(gt["claim_status"].iloc[i]).strip().lower()
        p_val = str(pred["claim_status"].iloc[i]).strip().lower()
        match = "✅" if truth == p_val else "❌"
        print(f"  {match} row {i+1:>2} user={uid} | expected={truth} | got={p_val}")


if __name__ == "__main__":
    if not PREDICTIONS.exists():
        print("❌ sample_output.csv not found. Run: python process.py sample")
    else:
        evaluate()
