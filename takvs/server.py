"""Starts llama.cpp's llama-server and talks to it over HTTP (localhost only)."""
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


class LlamaServer:
    def __init__(self, model):
        self.m = model
        self.url = f"http://127.0.0.1:{model['port']}"
        self.proc, self.key, self.log = None, None, None

    def ensure(self, level):
        """(Re)start the server if the cache settings differ. True if restarted."""
        key = (level["type"], level["ctx"])
        if self.proc and self.key == key and self.proc.poll() is None:
            return False
        self.stop()
        m = self.m
        cmd = [m["server"], "-m", m["path"], "--host", "127.0.0.1",
               "--port", str(m["port"]), "-ngl", str(m["gpu_layers"]),
               "-c", str(level["ctx"]), "-ctk", level["type"], "-ctv", level["type"],
               "-fa", "on", "-np", "1", "--cache-ram", "0", "--fit", "off",
               "--seed", str(m["seed"])]
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2).close()
                if self.proc.poll() is None:
                    self.key = key
                    return True
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"llama-server did not start. Read the log: {self.log.name}")

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None

    def _open(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=600)

    def post(self, path, body):
        with self._open(path, body) as r:
            return json.load(r)

    def stream(self, body):
        with self._open("/completion", {**body, "stream": True}) as r:
            for line in r:
                if line.startswith(b"data: "):
                    yield json.loads(line[6:])
