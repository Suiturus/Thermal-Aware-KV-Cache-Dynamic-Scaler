"""Generates text in chunks, checking the policy before each chunk."""
import time

from .policy import evict, make_policy
from .telemetry import Sampler, energy_joules


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def generate(server, cfg, policy_name, prompt, n_tokens, sensor,
             chat=False, ignore_eos=True, policy=None):
    c, levels = cfg["controller"], cfg["levels"]
    # Pass `policy` to keep the controller's level across several requests.
    policy = policy or make_policy(policy_name, c)
    server.ensure(levels[getattr(policy, "level", 0)])
    if chat:
        prompt = server.post("/apply-template",
                             {"messages": [{"role": "user", "content": prompt}]})["prompt"]
    context = server.post("/tokenize", {"content": prompt, "add_special": not chat,
                                        "parse_special": True})["tokens"]
    prompt_len, evicted, switches = len(context), 0, []
    text, times, count, used = [], [], 0, set()

    with Sampler(sensor, cfg["benchmark"]["sample_hz"]) as sampler:
        start = time.perf_counter()
        while count < n_tokens:
            chunk = min(c["chunk"], n_tokens - count)
            try:
                temp = sampler.sensor.read()["temp_c"]
            except Exception:
                temp = sampler.rows[-1]["temp_c"] if sampler.rows else 0.0
            level = policy.decide(time.perf_counter(), temp,
                                  prompt_len + count)  # length before eviction
            t0 = time.perf_counter()
            restarted = server.ensure(levels[level])
            if restarted:
                switches.append({"at_token": count, "level": level,
                                 "seconds": time.perf_counter() - t0})
            sampler.level = level
            used.add(level)
            before = len(context)
            context = evict(context, levels[level]["ctx"] - chunk - 8,
                            c["keep_head"], c["keep_fraction"])
            evicted += before - len(context)

            new, stopped = [], False
            for ev in server.stream({"prompt": context, "n_predict": chunk,
                                     "cache_prompt": True, "return_tokens": True,
                                     "temperature": 0.0, "ignore_eos": ignore_eos}):
                if "error" in ev:
                    raise RuntimeError(ev["error"])
                text.append(ev.get("content", ""))
                ids = ev.get("tokens") or []
                if ids:
                    times.extend([time.perf_counter()] * len(ids))
                    new.extend(ids)
                    sampler.tokens += len(ids)
                if ev.get("stop"):
                    stopped = ev.get("stop_type") in ("eos", "word")
            context = context + new
            count += len(new)
            if stopped or not new:
                break

    rows = sampler.rows
    gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    hot = next((r["t"] - start for r in rows if r["throttled"]), None)
    joules = energy_joules(rows)
    duration = times[-1] - start if times else 0
    elapsed = rows[-1]["t"] - rows[0]["t"] if len(rows) >= 2 else 0
    avg_power = joules / elapsed if elapsed > 0 else (rows[0]["power_w"] if rows else None)
    summary = {
        "policy": policy_name, "sensor": sensor.name,
        "prompt_tokens": prompt_len, "generated_tokens": count,
        "evicted_tokens": evicted, "levels_used": sorted(used), "duration_s": duration,
        "ttft_s": times[0] - start if times else None,
        "tokens_per_s": count / duration if duration else None,
        "itl_p95_ms": percentile(gaps, 95), "itl_p99_ms": percentile(gaps, 99),
        "energy_j": joules, "j_per_token": joules / count if count else None,
        "avg_power_w": avg_power,
        "peak_temp_c": max((r["temp_c"] for r in rows), default=None),
        "time_to_throttle_s": hot, "switches": switches,
    }
    for r in rows:
        r["t"] -= start
    return summary, rows, "".join(text)
