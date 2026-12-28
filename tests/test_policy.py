import tempfile
import unittest
from pathlib import Path

from takvs.cli import save
from takvs.policy import ContextPolicy, FixedPolicy, ThermalPolicy, evict, make_policy
from takvs.runner import generate
from takvs.telemetry import FakeSensor, energy_joules


class _MockServer:
    def __init__(self):
        self.ensured = []

    def ensure(self, level):
        key = (level["type"], level["ctx"])
        changed = not self.ensured or self.ensured[-1] != key
        self.ensured.append(key)
        return changed

    def post(self, path, body):
        if path == "/tokenize":
            return {"tokens": [1, 2, 3]}
        return {"prompt": body["messages"][0]["content"]}

    def stream(self, body):
        yield {"content": "ok", "tokens": [10, 11], "stop": True, "stop_type": "eos"}


class Tests(unittest.TestCase):
    def test_hysteresis(self):
        p = ThermalPolicy(80, 70, cooldown_s=0)
        self.assertEqual([p.decide(i, t, 0) for i, t in enumerate(
            [60, 81, 75, 85, 85, 85, 69, 75])], [0, 1, 1, 2, 3, 3, 2, 2])

    def test_cooldown(self):
        p = ThermalPolicy(80, 70, cooldown_s=20)
        self.assertEqual([p.decide(t, 90, 0) for t in (0, 5, 25)], [1, 1, 2])

    def test_evict_keeps_head_and_tail(self):
        out = evict(list(range(100)), limit=50, keep_head=4, keep_fraction=0.8)
        self.assertEqual(out, [0, 1, 2, 3] + list(range(64, 100)))

    def test_energy(self):
        rows = [{"t": 0, "power_w": 10}, {"t": 2, "power_w": 30}]
        self.assertEqual(energy_joules(rows), 40)

    def test_baselines_and_factory(self):
        self.assertEqual(FixedPolicy(2).decide(0, 99, 9999), 2)
        c = ContextPolicy([4096, 8192, 12288])
        self.assertEqual([c.decide(0, 50, n) for n in (100, 4096, 9000, 13000)], [0, 1, 2, 3])
        self.assertIsInstance(make_policy("takvs", {"upper_c": 68, "lower_c": 65, "cooldown_s": 20}),
                              ThermalPolicy)

    def test_generate_preserves_persistent_policy_level(self):
        cfg = {
            "controller": {"upper_c": 90.0, "lower_c": 50.0, "cooldown_s": 20.0,
                           "chunk": 8, "keep_head": 2, "keep_fraction": 0.75},
            "levels": [{"type": "f16", "ctx": 1024}, {"type": "q8_0", "ctx": 1024}],
            "benchmark": {"sample_hz": 5.0},
        }
        p = ThermalPolicy(90.0, 50.0, cooldown_s=20.0, max_level=1)
        p.level = 1
        srv = _MockServer()
        summary, rows, text = generate(srv, cfg, "takvs", "hi", 4, FakeSensor(),
                                       ignore_eos=False, policy=p)
        self.assertEqual(srv.ensured[0], ("q8_0", 1024))
        self.assertEqual(text, "ok")
        self.assertIsNotNone(summary["avg_power_w"])
        self.assertTrue(rows)

    def test_save_handles_empty_rows(self):
        with tempfile.TemporaryDirectory() as d:
            save(d, {"ok": True}, [], "hello")
            self.assertTrue((Path(d) / "summary.json").exists())
            self.assertFalse((Path(d) / "timeline.csv").exists())


if __name__ == "__main__":
    unittest.main()
