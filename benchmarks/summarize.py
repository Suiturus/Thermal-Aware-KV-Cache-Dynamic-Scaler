"""Averages every summary.json per policy: python -m benchmarks.summarize results/<folder>"""
import json
import sys
from collections import defaultdict
from pathlib import Path

KEYS = ["j_per_token", "avg_power_w", "peak_temp_c", "time_to_throttle_s", "ttft_s",
        "tokens_per_s", "evicted_tokens", "itl_p95_ms", "itl_p99_ms", "recalled"]

if len(sys.argv) < 2:
    raise SystemExit("Usage: python -m benchmarks.summarize results/<folder>")

root = Path(sys.argv[1])
groups = defaultdict(list)
for f in root.rglob("summary.json"):
    s = json.loads(f.read_text(encoding="utf-8"))
    groups[s["policy"]].append(s)

if not groups:
    raise SystemExit(f"No summary.json files found under {root}")

for policy, runs in sorted(groups.items()):
    print(f"\n{policy}  ({len(runs)} results, sensor={runs[0]['sensor']})")
    for k in KEYS:
        v = [r[k] for r in runs if r.get(k) is not None]
        if v:
            print(f"  {k:20s} {sum(v) / len(v):10.3f}  (from {len(v)})")
