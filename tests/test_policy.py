import unittest

from takvs.policy import ThermalPolicy, evict
from takvs.telemetry import energy_joules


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


if __name__ == "__main__":
    unittest.main()
