"""The four tests from the project goals.

python -m benchmarks.run sustained|shock|retention|hysteresis
"""
import argparse
import random
import time
from pathlib import Path

from takvs.cli import POLICIES, common_args, load_config, make_sensor, save
from takvs.policy import make_policy
from takvs.runner import generate
from takvs.server import LlamaServer

TASK = "\n\nSummarize the text above, then continue it as a long story.\n"


def _safe_temp(sensor):
    try:
        return sensor.read()["temp_c"]
    except Exception as e:
        print(f"  sensor read failed ({e}), retrying...")
        return None


def cool_down(sensor, target, max_wait_s=180):
    if sensor.name == "fake":
        sensor.__init__()
        return
    deadline = time.monotonic() + max_wait_s
    misses, prev_t, same_count = 0, None, 0
    while time.monotonic() < deadline:
        t = _safe_temp(sensor)
        if t is not None:
            misses = 0
            if t <= target:
                return
            same_count = same_count + 1 if t == prev_t else 1
            prev_t = t
            if same_count >= 6:
                print(f"  sensor stuck at {t} C (GPU likely in D3cold), continuing")
                return
            print(f"  cooling: {t} C, waiting for {target} C")
        else:
            misses += 1
            if misses >= 4:
                print("  GPU asleep (D3cold), continuing")
                return
        time.sleep(15)
    print(f"  cool_down timed out after {max_wait_s}s, continuing")


def preheat(server, cfg, sensor, story, limit_s=600):
    """Runs the full cache until the GPU is hot."""
    end = time.monotonic() + limit_s
    while True:
        t = _safe_temp(sensor)
        if t is not None and t >= cfg["benchmark"]["preheat_to_c"]:
            return
        if time.monotonic() > end:
            raise SystemExit("Could not reach preheat_to_c. Lower it in config.toml.")
        generate(server, cfg, "full", story, 256, sensor)


def haystack(corpus, words, seed):
    """Filler text with 3 secret codes placed at 10%, 50% and 90%."""
    rng = random.Random(seed)
    body = corpus.split()[:words]
    needles = []
    for place, name in [(0.9, "green door"), (0.5, "blue door"), (0.1, "red door")]:
        code = str(rng.randint(100000, 999999))
        body.insert(int(len(body) * place), f"The secret code for the {name} is {code}.")
        needles.append((int(place * 100), name, code))
    return " ".join(body), needles[::-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=["sustained", "shock", "retention", "hysteresis"])
    common_args(p)
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument("--data", default="data/wiki.test.txt")
    p.add_argument("--tokens", type=int, default=8000)
    p.add_argument("--context-words", type=int, help="length of the input text")
    p.add_argument("--runs", type=int)
    p.add_argument("--cycles", type=int, default=3, help="hysteresis test only")
    p.add_argument("--load-s", type=float, default=300)
    p.add_argument("--idle-s", type=float, default=120)
    a = p.parse_args()

    cfg = load_config(a.config)
    bench = cfg["benchmark"]
    sensor = make_sensor(a.sensor)
    server = LlamaServer(cfg["model"])
    corpus = Path(a.data).read_text(encoding="utf-8")
    words = a.context_words or (8000 if a.test == "retention" else 3000)
    out = Path("results") / f"{a.test}-{time.strftime('%Y%m%d-%H%M%S')}"

    try:
        for run in range(a.runs or bench["runs"]):
            for policy in a.policies:
                print(f"{a.test}: policy={policy} run={run}")
                cool_down(sensor, bench["cool_to_c"])
                folder = out / policy / f"run{run}"
                story = " ".join(corpus.split()[:words]) + TASK
                # One controller per run, so its level carries across requests.
                controller = make_policy(policy, cfg["controller"])

                if a.test == "shock":
                    preheat(server, cfg, sensor, story)
                if a.test in ("sustained", "shock"):
                    save(folder, *generate(server, cfg, policy, story, a.tokens, sensor,
                                           policy=controller))
                elif a.test == "hysteresis":
                    for cycle in range(a.cycles):
                        end, i = time.monotonic() + a.load_s, 0
                        while time.monotonic() < end:
                            save(folder / f"cycle{cycle}-{i}",
                                 *generate(server, cfg, policy, story, a.tokens, sensor,
                                           policy=controller))
                            i += 1
                        time.sleep(a.idle_s)
                else:
                    text, needles = haystack(corpus, words, cfg["model"]["seed"] + run)
                    # Heat the device first so the test runs under thermal load.
                    preheat(server, cfg, sensor, story)
                    # Let the controller react to the heat before the questions.
                    generate(server, cfg, policy, story, 1024, sensor, policy=controller)
                    for place, name, code in needles:
                        question = (f"{text}\n\nWhat is the secret code for the {name}? "
                                    "Reply with the number only.")
                        s, rows, answer = generate(server, cfg, policy, question, 24,
                                                   sensor, chat=True, ignore_eos=False,
                                                   policy=controller)
                        s.update(needle_position_pct=place, recalled=int(code in answer))
                        save(folder / f"needle{place}", s, rows, answer)
    finally:
        server.stop()
        if hasattr(sensor, "close"):
            sensor.close()
    print("Results in", out)


if __name__ == "__main__":
    main()
