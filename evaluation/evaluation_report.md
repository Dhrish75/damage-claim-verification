# Evaluation Report

## System Overview

Each claim is processed with a single Claude claude-sonnet-4-6 multimodal API call containing:
- All submitted images (base64)
- User claim transcript
- User history context
- Evidence requirements for the object type

---

## Approximate Model Calls

| Phase | Rows | Images/Row (est.) | Total API Calls |
|---|---|---|---|
| Sample evaluation | ~10 | ~2 | ~10 |
| Full test set | ~50 | ~2 | ~50 |

One API call per claim row (all images batched into one message).

---

## Approximate Token Usage

Per claim (estimate):
- **Input tokens**: ~800 (prompt) + ~1,500 per image (vision tokens at 512px) ≈ ~3,800 for 2 images
- **Output tokens**: ~250 (JSON response)

For 50 test rows at avg 2 images each:
- Input:  ~190,000 tokens
- Output: ~12,500 tokens
- Total:  ~202,500 tokens

---

## Images Processed

- Sample set: ~20 images (est.)
- Full test set: ~100 images (est.)

---

## Approximate Cost (Full Test Set)

Pricing assumptions — Claude claude-sonnet-4-6 (as of mid-2025):
- Input:  $3.00 / 1M tokens
- Output: $15.00 / 1M tokens

```
Input cost:  190,000 / 1,000,000 × $3.00  = $0.57
Output cost:  12,500 / 1,000,000 × $15.00 = $0.19
───────────────────────────────────────────────
Total:                                       ~$0.76
```

---

## Latency / Runtime

- Per claim: ~3–6 seconds (vision processing + generation)
- 50 claims sequential with 0.5s sleep: ~4–6 minutes total
- No parallel batching in v1; can parallelize with `concurrent.futures` in future iterations

---

## TPM / RPM Considerations

Claude claude-sonnet-4-6 limits (Tier 1):
- ~50 RPM, ~40K TPM

Mitigation in current implementation:
- 0.5s sleep between calls to stay under RPM
- Exponential backoff on `RateLimitError` (up to 3 retries)
- Single call per claim (no redundant calls)
- No caching implemented in v1; image hashing cache is a future improvement

---

## Batching / Caching / Retry Strategy

| Concern | Current Approach |
|---|---|
| Batching | All images per claim in one API call |
| Retry | 3 retries with exponential delay |
| Caching | None (v1); planned: MD5 hash images to skip re-processing |
| Throttle | 0.5s sleep between claims |
| Rate limits | RateLimitError caught → wait and retry |

---

## Planned Improvements (v2+)

- Parallel processing with semaphore-bounded thread pool
- Image hash cache to skip duplicate images across claims
- Confidence thresholds to route low-confidence outputs to manual review
- Stricter output validation (coerce to allowed value lists post-parse)
