# Tuning log

## 2026-12-31 guard.bucket_refill_units_per_s 40,000/4,000 -> 10,000/1,000 (Paid/Free)
- Hypothesis: a tenant's steady rate should not exceed what one prefill replica can process.
- Workload: none run; sized for 1 prefill + 1 decode replica of Qwen3.5-4B, one A100 40GB each (SI-038)
- Before / after: not measured; based on the placeholder `r_base_tps` of 10,000
- Decision: keep until `r_base_tps` is calibrated, then recalculate
