"""python -m takvs.cli --policy takvs --prompt "Tell me a story" """
import argparse
import csv
import json
import time
import tomllib
from pathlib import Path

from .runner import generate
from .server import LlamaServer
from .telemetry import FakeSensor, NvmlSensor

POLICIES = ["full", "static", "unaware", "takvs"]


def load_config(path="config.toml"):
    with open(path, "rb") as f:
        return tomllib.load(f)


def make_sensor(name):
    return FakeSensor() if name == "fake" else NvmlSensor()


def save(folder, summary, rows, text):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (folder / "output.txt").write_text(text, encoding="utf-8")
    if rows:
        with open(folder / "timeline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def common_args(p):
    p.add_argument("--config", default="config.toml")
    p.add_argument("--sensor", choices=["nvml", "fake"], default="nvml")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument("--policy", choices=POLICIES, default="takvs")
    p.add_argument("--prompt", required=True)
    p.add_argument("--tokens", type=int, default=512)
    a = p.parse_args()
    cfg = load_config(a.config)
    sensor = make_sensor(a.sensor)
    server = LlamaServer(cfg["model"])
    try:
        summary, rows, text = generate(server, cfg, a.policy, a.prompt, a.tokens,
                                       sensor, chat=True, ignore_eos=False)
    finally:
        server.stop()
        if hasattr(sensor, "close"):
            sensor.close()
    folder = f"results/cli-{time.strftime('%Y%m%d-%H%M%S')}"
    save(folder, summary, rows, text)
    print(text)
    print(json.dumps(summary, indent=2))
    print("Saved to", folder)


if __name__ == "__main__":
    main()
