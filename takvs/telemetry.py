"""Reads GPU temperature and power, and records them in the background."""
import threading
import time


class NvmlSensor:
    name = "nvml"

    def __init__(self, index=0):
        import pynvml  # from the nvidia-ml-py package
        self.n = pynvml
        self._lock = threading.Lock()
        self._last = None
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def read(self):
        with self._lock:
            return self._read_unlocked()

    def _read_unlocked(self):
        n, h = self.n, self.h
        temp_c = n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)
        try:
            power_w = n.nvmlDeviceGetPowerUsage(h) / 1000.0
        except n.NVMLError:
            power_w = self._last["power_w"] if self._last else 0.0
        try:
            mem_clock = n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM)
        except n.NVMLError:
            mem_clock = self._last["mem_clock_mhz"] if self._last else 0
        try:
            reasons = n.nvmlDeviceGetCurrentClocksThrottleReasons(h)
            thermal = (n.nvmlClocksThrottleReasonSwThermalSlowdown
                       | n.nvmlClocksThrottleReasonHwThermalSlowdown)
            throttled = int(bool(reasons & thermal))
        except n.NVMLError:
            throttled = 0
        self._last = {
            "temp_c": temp_c,
            "power_w": power_w,
            "mem_clock_mhz": mem_clock,
            "throttled": throttled,
        }
        return dict(self._last)

    def close(self):
        try:
            self.n.nvmlShutdown()
        except self.n.NVMLError:
            pass


class FakeSensor:
    """Simulated numbers, ONLY for testing the code without an NVIDIA GPU."""
    name = "fake"

    def __init__(self):
        self.start = time.perf_counter()

    def read(self):
        t = time.perf_counter() - self.start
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
        self.rows.append({"t": time.perf_counter(), "tokens": self.tokens,
                          "level": self.level, **self.sensor.read()})

    def run(self):
        while not self._done.wait(self.period):
            try:
                self.sample()
            except Exception as e:
                print('skipped a reading:', e)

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
