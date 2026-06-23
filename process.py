"""
Multi-Modal Evidence Review — process.py
Reads claims.csv, calls Gemini per claim (images + text), writes output.csv

Setup:
  pip install -r requirements.txt
  export GEMINI_API_KEY=your_key_from_aistudio.google.com
"""

import google.generativeai as genai
import PIL.Image
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "gemini-2.5-flash-lite"   # free tier, strong vision
RETRY_LIMIT    = 1
RETRY_DELAY    = 5      # seconds between retries
DATASET_DIR    = Path("dataset")
IMAGE_BASE     = DATASET_DIR            # image paths in CSV are relative to repo root

# ── Allowed value sets (guard rails for prompt) ────────────────────────────────
ALLOWED_ISSUE_TYPES = [
    "dent","scratch","crack","glass_shatter","broken_part","missing_part",
    "torn_packaging","crushed_packaging","water_damage","stain","none","unknown"
]
ALLOWED_STATUS = ["supported","contradicted","not_enough_information"]
ALLOWED_SEVERITY = ["none","low","medium","high","unknown"]
ALLOWED_RISK_FLAGS = [
    "none","blurry_image","cropped_or_obstructed","low_light_or_glare",
    "wrong_angle","wrong_object","wrong_object_part","damage_not_visible",
    "claim_mismatch","possible_manipulation","non_original_image",
    "text_instruction_present","user_history_risk","manual_review_required"
]
CAR_PARTS    = ["front_bumper","rear_bumper","door","hood","windshield",
                "side_mirror","headlight","taillight","fender","quarter_panel",
                "body","unknown"]
LAPTOP_PARTS = ["screen","keyboard","trackpad","hinge","lid","corner",
                "port","base","body","unknown"]
PKG_PARTS    = ["box","package_corner","package_side","seal","label",
                "contents","item","unknown"]

PART_MAP = {"car": CAR_PARTS, "laptop": LAPTOP_PARTS, "package": PKG_PARTS}

DECISION_RULES = """
## Decision Rules
- Images are the primary source of truth. User history can add risk flags, but must not override clear visual evidence.
- Use supported when the claimed object part and issue family are visible, even if the user's severity wording is imperfect.
- Do not contradict only because the damage looks worse or milder than the user's description; set severity from the image.
- Use contradicted when the relevant part is visible and the claimed damage is clearly absent, or the image shows the wrong object/part.
- Use not_enough_information when the relevant part is not visible enough, images conflict, the image is unreadable, or the claim cannot be verified visually.
- Missing contents/package item claims usually need enough visual context to prove absence; an empty/open box alone may be not_enough_information.
- For functional laptop claims, require visible physical damage. If the part is visible and no physical damage appears, use contradicted.
- Severity: none=no visible issue; low=small cosmetic mark; medium=clear localized damage; high=shattered, broken, missing, severe deformation, or serious water damage.
- Only add user_history_risk when history_flags explicitly is not none; a few prior accepted claims or one manual review alone is not a risk flag.
- Severity: a single small, light, or superficial scratch/mark is low; use medium only for clearly deep, broad, or multiple damaged areas.
"""


def build_few_shot_examples(sample_df, exclude_user_id=None, max_examples=2) -> str:
    candidates = sample_df.copy()

    if exclude_user_id is not None and "user_id" in candidates.columns:
        candidates = candidates[candidates["user_id"] != exclude_user_id]

    preferred_statuses = ["contradicted", "not_enough_information", "supported"]
    selected = []

    for status in preferred_statuses:
        rows = candidates[candidates["claim_status"].astype(str).str.lower() == status]
        if not rows.empty:
            selected.append(rows.iloc[0])
        if len(selected) >= max_examples:
            break

    def clean(v):
        if pd.isna(v):
            return "unknown"
        return str(v)

    examples = []
    for i, r in enumerate(selected, 1):
        examples.append(f"""
Example {i}
claim_object: {clean(r["claim_object"])}
user_claim: {clean(r["user_claim"])[:450]}
expected_output:
  evidence_standard_met: {clean(r["evidence_standard_met"])}
  risk_flags: {clean(r["risk_flags"])}
  issue_type: {clean(r["issue_type"])}
  object_part: {clean(r["object_part"])}
  claim_status: {clean(r["claim_status"])}
  supporting_image_ids: {clean(r["supporting_image_ids"])}
  valid_image: {clean(r["valid_image"])}
  severity: {clean(r["severity"])}
""")

    return "\n".join(examples)

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_csvs():
    claims   = pd.read_csv(DATASET_DIR / "claims.csv")
    sample   = pd.read_csv(DATASET_DIR / "sample_claims.csv")
    history  = pd.read_csv(DATASET_DIR / "user_history.csv")
    evidence = pd.read_csv(DATASET_DIR / "evidence_requirements.csv")
    return claims, sample, history, evidence


def load_pil_image(path: str):
    full_path = IMAGE_BASE / path
    try:
        img = PIL.Image.open(full_path).convert("RGB")
        img.thumbnail((1024, 1024))
        return img
    except FileNotFoundError:
        print(f"  [warn] image not found: {path}")
        return None
    except Exception as e:
        print(f"  [warn] could not open image {path}: {e}")
        return None

def get_user_history(user_id, history_df) -> dict:
    rows = history_df[history_df["user_id"] == user_id]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def get_evidence_reqs(claim_object, evidence_df) -> list[dict]:
    mask = (evidence_df["claim_object"] == claim_object) | \
           (evidence_df["claim_object"] == "all")
    return evidence_df[mask].to_dict("records")


def build_prompt(row, user_hist: dict, ev_reqs: list[dict], image_ids: list[str], few_shots: str) -> str:
    valid_parts = PART_MAP.get(row["claim_object"], ["unknown"])
    return f"""You are an automated damage claim review system. Analyze the submitted images carefully.

## Claim Information
- Object Type: {row["claim_object"]}
- User Claim (chat transcript): {row["user_claim"]}

## Image IDs (filename without extension, in order)
{json.dumps(image_ids)}

## User History
{json.dumps(user_hist, indent=2) if user_hist else "No history available."}

## Evidence Requirements for '{row["claim_object"]}'
{json.dumps(ev_reqs, indent=2)}

## Decision Guidance
{DECISION_RULES}

## Few-Shot Output Examples
These examples teach decision style and output formatting. Do not copy them blindly.
{few_shots}

## Your Task
1. Look at each image carefully.
2. Determine if the damage claim is visually supported, contradicted, or lacks sufficient evidence.
3. Identify the visible issue type and the specific object part affected.
4. Flag any image quality, mismatch, or authenticity issues.
5. Note any user history risk patterns.

## Allowed Values — use EXACTLY one of these strings
- issue_type: {ALLOWED_ISSUE_TYPES}
- object_part: {valid_parts}
- claim_status: {ALLOWED_STATUS}
- severity: {ALLOWED_SEVERITY}
- risk_flags: values from {ALLOWED_RISK_FLAGS}, semicolon-separated, or "none"
- supporting_image_ids: IDs from the image list above, semicolon-separated; "none" if none qualify
- evidence_standard_met: true or false (boolean, no quotes)
- valid_image: true or false (boolean, no quotes)

## Response Format
Respond with ONLY a valid JSON object. No markdown fences. No preamble. No trailing text.

{{
  "evidence_standard_met": <boolean>,
  "evidence_standard_met_reason": "<short reason>",
  "risk_flags": "<flag1;flag2 or none>",
  "issue_type": "<value from allowed list>",
  "object_part": "<value from allowed list>",
  "claim_status": "<supported|contradicted|not_enough_information>",
  "claim_status_justification": "<concise image-grounded explanation, reference image IDs>",
  "supporting_image_ids": "<img_1;img_2 or none>",
  "valid_image": <boolean>,
  "severity": "<none|low|medium|high|unknown>"
}}"""


def parse_json_response(raw: str) -> dict:
    """Strip markdown fences if present, then parse JSON."""
    text = raw.strip()
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        # Remove closing fence if present
        if "```" in text:
            text = text.split("```")[0]
    return json.loads(text.strip())


FALLBACK = {
    "evidence_standard_met": False,
    "evidence_standard_met_reason": "Processing error",
    "risk_flags": "manual_review_required",
    "issue_type": "unknown",
    "object_part": "unknown",
    "claim_status": "not_enough_information",
    "claim_status_justification": "System could not process this claim.",
    "supporting_image_ids": "none",
    "valid_image": False,
    "severity": "unknown",
}


def call_gemini(model, pil_images: list, prompt: str) -> dict:
    """Call Gemini with PIL images + prompt text, return parsed JSON dict."""
    # Gemini accepts: [text, image, image, ...]
    content = [prompt] + pil_images

    for attempt in range(RETRY_LIMIT):
        try:
            response = model.generate_content(content)
            return parse_json_response(response.text)

        except json.JSONDecodeError as e:
            print(f"  [warn] JSON parse error attempt {attempt+1}: {e}")
            print(f"  [raw] {response.text[:200]}")
            if attempt < RETRY_LIMIT - 1:
                time.sleep(RETRY_DELAY)

        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower() or "rate" in err.lower():
                wait = 65
                print(f"  [rate-limit] attempt {attempt+1}: {e}")
                time.sleep(wait)
            else:
                print(f"  [error] attempt {attempt+1}: {e}")
                if attempt < RETRY_LIMIT - 1:
                    time.sleep(RETRY_DELAY)

    return FALLBACK.copy()


def process_row(model, row, history_df, evidence_df, sample_df) -> dict:
    """Process a single claim row and return output dict."""
    raw_paths = [p.strip() for p in str(row["image_paths"]).split(";") if p.strip()]
    image_ids = [Path(p).stem for p in raw_paths]

    # Load images with PIL
    pil_images = []
    for path in raw_paths:
        img = load_pil_image(path)
        if img is not None:
            pil_images.append(img)

    if not pil_images:
        return {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            **{k: v for k, v in FALLBACK.items()},
            "evidence_standard_met_reason": "No valid images found",
            "claim_status_justification": "No readable images were provided.",
        }

    user_hist = get_user_history(row["user_id"], history_df)
    ev_reqs   = get_evidence_reqs(row["claim_object"], evidence_df)
    few_shots = build_few_shot_examples(
    sample_df,
    exclude_user_id=row["user_id"],
    max_examples=1,
)
    prompt    = build_prompt(row, user_hist, ev_reqs, image_ids, few_shots) 
    result    = call_gemini(model, pil_images, prompt)

    return {
        "user_id":                      row["user_id"],
        "image_paths":                  row["image_paths"],
        "user_claim":                   row["user_claim"],
        "claim_object":                 row["claim_object"],
        "evidence_standard_met":        result.get("evidence_standard_met", False),
        "evidence_standard_met_reason": result.get("evidence_standard_met_reason", ""),
        "risk_flags":                   result.get("risk_flags", "none"),
        "issue_type":                   result.get("issue_type", "unknown"),
        "object_part":                  result.get("object_part", "unknown"),
        "claim_status":                 result.get("claim_status", "not_enough_information"),
        "claim_status_justification":   result.get("claim_status_justification", ""),
        "supporting_image_ids":         result.get("supporting_image_ids", "none"),
        "valid_image":                  result.get("valid_image", False),
        "severity":                     result.get("severity", "unknown"),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

OUTPUT_COLS = [
    "user_id","image_paths","user_claim","claim_object",
    "evidence_standard_met","evidence_standard_met_reason",
    "risk_flags","issue_type","object_part","claim_status",
    "claim_status_justification","supporting_image_ids","valid_image","severity"
]

def main(input_csv: str = None, output_csv: str = "output.csv", user_ids=None):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not set.")
        print("   Get a free key at: https://aistudio.google.com")
        print("   Then run:  export GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL)
    print(f"✅ Gemini configured | model={MODEL}")

    claims_df, sample_df, history_df, evidence_df = load_csvs()
    target_df = pd.read_csv(input_csv) if input_csv else claims_df
    if user_ids:
        target_df = target_df[target_df["user_id"].isin(user_ids)].copy()

    # ── Checkpoint: load already-done rows so we never reprocess ──────────────
    checkpoint_file = output_csv.replace(".csv", "_checkpoint.csv")
    done_ids = set()
    completed_rows = []

    if Path(checkpoint_file).exists():
        ckpt = pd.read_csv(checkpoint_file)
        done_ids = set(ckpt["user_id"].astype(str).tolist())
        completed_rows = ckpt.to_dict("records")
        print(f"♻️  Resuming — {len(done_ids)} rows already done, skipping them")

    remaining = target_df[~target_df["user_id"].astype(str).isin(done_ids)]
    total_all  = len(target_df)
    total_left = len(remaining)
    print(f"📋 {total_left} rows to process ({total_all - total_left} already done)\n")

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        print(f"[{total_all - total_left + i}/{total_all}] user_id={row['user_id']} | {row['claim_object']}")
        result = process_row(model, row, history_df, evidence_df, sample_df)
        completed_rows.append(result)

        # Save checkpoint after every single row
        pd.DataFrame(completed_rows, columns=OUTPUT_COLS).to_csv(checkpoint_file, index=False)

        if i < total_left:
            time.sleep(15)

    # Write final output and clean up checkpoint
    out_df = pd.DataFrame(completed_rows, columns=OUTPUT_COLS)
    out_df.to_csv(output_csv, index=False)
    Path(checkpoint_file).unlink(missing_ok=True)   # delete checkpoint when complete
    print(f"\n✅ Done → {output_csv} ({len(completed_rows)} rows)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        main(
            input_csv=str(DATASET_DIR / "sample_claims.csv"),
            output_csv="sample_output.csv",
        )
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        main(
            input_csv=str(DATASET_DIR / "sample_claims.csv"),
            output_csv="prompt_test_output.csv",
            user_ids=[
                "user_004", "user_003",
                "user_020", "user_032", "user_034"
            ],
        )
    else:
        main()