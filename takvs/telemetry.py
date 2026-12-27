"""Reads GPU temperature and power, and records them in the background."""
import threading
import time


class NvmlSensor:
    name = "nvml"

    def __init__(self, index=0):
        import pynvml  # from the nvidia-ml-py package
        self.n = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def read(self):
        n, h = self.n, self.h
        reasons = n.nvmlDeviceGetCurrentClocksThrottleReasons(h)
        thermal = (n.nvmlClocksThrottleReasonSwThermalSlowdown
                   | n.nvmlClocksThrottleReasonHwThermalSlowdown)
        return {
            "temp_c": n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
            "power_w": n.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "mem_clock_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM),
            "throttled": int(bool(reasons & thermal)),
        }


class FakeSensor:
    """Simulated numbers, ONLY for testing the code without an NVIDIA GPU."""
    name = "fake"

    def __init__(self):
        self.start = time.monotonic()

    def read(self):
        t = time.monotonic() - self.start
        temp = min(60 + 10 * t, 85)
        return {"temp_c": temp, "power_w": 50.0, "mem_clock_mhz": 0,
                "throttled": int(temp >= 85)}


class Sampler(threading.Thread):
    def __init__(self, sensor, hz):
        super().__init__(daemon=True)
        self.sensor, self.period = sensor, 1.0 / hz
        self.rows, self.tokens, self.level = [], 0, 0
        self._done = threading.Event()

    def sample(self):
        self.rows.append({"t": time.monotonic(), "tokens": self.tokens,
                          "level": self.level, **self.sensor.read()})

    def run(self):
        while not self._done.wait(self.period):
            self.sample()

    def __enter__(self):
        self.sample()
        self.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        self.join()
        self.sample()


def energy_joules(rows):
    """Area under the power-over-time curve."""
    return sum((a["power_w"] + b["power_w"]) / 2 * (b["t"] - a["t"])
               for a, b in zip(rows, rows[1:]))
