"""Perplexity (lower is better) for cache types f16, q8_0, q4_0.

Level 3 (eviction) cannot be measured with llama-perplexity.
"""
import argparse
import subprocess

from takvs.cli import load_config

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", default="config.toml")
p.add_argument("--data", default="data/wiki.test.txt")
p.add_argument("--ctx", type=int, default=4096)
a = p.parse_args()
m = load_config(a.config)["model"]

for kind in ["f16", "q8_0", "q4_0"]:
    print(f"===== KV cache {kind} =====", flush=True)
    subprocess.run([m["perplexity"], "-m", m["path"], "-f", a.data, "-c", str(a.ctx),
                    "-ngl", str(m["gpu_layers"]), "-fa", "on", "-ctk", kind, "-ctv", kind,
                    "--seed", str(m["seed"])], check=True)
