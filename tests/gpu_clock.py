"""GPU clock and temperature guard for benchmarks on a GB10 box (run on the host, next to the server).

The GB10 throttles: a vLLM start (CPU-heavy compilation), a long prefill or many streams can push the hottest thermal
zone past ~80 C, and a thermal governor or the firmware then lowers the GPU clock for a minute or two. Decode speed
measured during that window is not comparable with a run at full clock. This module

  * waits (with a timeout) until the graphics clock is back on its plateau before a measurement section, and
  * samples the clock and the hottest thermal zone during the section, reporting mean AND minimum clock and max
    temperature, so a dip in the middle of a section is visible in the results.

Uses `nvidia-smi --query-gpu=clocks.gr` and /sys/class/thermal; both are optional (no data -> None).
"""
import glob, subprocess, threading, time


def gpu_clock_mhz():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split()
        return int(out[0]) if out else None
    except Exception:
        return None


def max_zone_temp_c():
    temps = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            temps.append(int(open(p).read()) / 1000)
        except Exception:
            pass
    return max(temps) if temps else None


def wait_for_clock(min_mhz, timeout_s=180, poll_s=2.0):
    """Wait until the GPU clock is >= min_mhz while idle. Returns (seconds waited, reached, last clock)."""
    t0 = time.time()
    clk = gpu_clock_mhz()
    while clk is not None and clk < min_mhz and time.time() - t0 < timeout_s:
        time.sleep(poll_s)
        clk = gpu_clock_mhz()
    return round(time.time() - t0, 1), clk is None or clk >= min_mhz, clk


class Sampler:
    """Context manager sampling clock and temperature every `period_s` during a section."""

    def __init__(self, period_s=0.5):
        self.period_s, self.clocks, self.temps = period_s, [], []
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            c, t = gpu_clock_mhz(), max_zone_temp_c()
            if c is not None:
                self.clocks.append(c)
            if t is not None:
                self.temps.append(t)
            self._stop.wait(self.period_s)

    def __enter__(self):
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()

    def stats(self):
        c = self.clocks
        return {"clock_mean_mhz": round(sum(c) / len(c)) if c else None, "clock_min_mhz": min(c) if c else None,
                "temp_max_c": max(self.temps) if self.temps else None}


def guarded(label, fn, min_mhz=0, timeout_s=180):
    """Run fn() after waiting for the clock plateau (if min_mhz > 0); return (fn result, clock/temperature record)."""
    rec = {}
    if min_mhz:
        waited, reached, clk = wait_for_clock(min_mhz, timeout_s)
        rec.update({"clock_wait_s": waited, "clock_reached": reached, "clock_at_start_mhz": clk})
    with Sampler() as s:
        out = fn()
    rec.update(s.stats())
    note = "" if rec.get("clock_reached", True) else f" [clock stayed at {rec.get('clock_at_start_mhz')} MHz after {rec.get('clock_wait_s')} s]"
    print(f"    {label}: clock mean {rec['clock_mean_mhz']} / min {rec['clock_min_mhz']} MHz, max zone {rec['temp_max_c']} C{note}", flush=True)
    return out, rec
