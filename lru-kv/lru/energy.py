"""GPU energy per answer, measured with Zeus.

On Volta and newer (the T4 is Turing, which counts) Zeus reads NVML's cumulative
energy counter, so a window is an exact counter difference rather than an estimate
from power samples. Idle power is measured once at start-up so each answer can be
split into static and dynamic energy.

No GPU or no Zeus means the meter is a no-op and everything stays None.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional


class GpuSampler:
    """Polls NVML in a background thread while a window is open.

    Per window it reports mean GPU utilization (share of time a kernel was
    running), mean memory utilization (share of time the memory controller was
    busy, a proxy for bandwidth pressure), mean and max power, mean SM clock and
    max memory used. High GPU% with low memory% means compute- or launch-bound;
    high memory% means memory-bound. NVML updates these every ~100 ms, so very
    short windows get few samples.
    """

    def __init__(self, device_index: int = 0, period_s: float = 0.05):
        import pynvml
        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.period = period_s
        self._samples: List[tuple] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self):
        nv, h = self.nv, self.h
        while not self._stop.is_set():
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h)
                self._samples.append((
                    u.gpu, u.memory,
                    nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    nv.nvmlDeviceGetMemoryInfo(h).used / 2 ** 20,
                ))
            except Exception:
                pass
            self._stop.wait(self.period)

    def begin(self):
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def end(self) -> Dict[str, Optional[float]]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        s = self._samples
        if not s:
            return {"samples": 0}
        n = len(s)
        return {
            "samples": n,
            "gpu_util": sum(x[0] for x in s) / n,
            "mem_util": sum(x[1] for x in s) / n,
            "power_w": sum(x[2] for x in s) / n,
            "power_max_w": max(x[2] for x in s),
            "sm_clock_mhz": sum(x[3] for x in s) / n,
            "mem_used_mb": max(x[4] for x in s),
        }


class EnergyMeter:
    def __init__(self, enabled: bool = True, idle_seconds: float = 5.0,
                 sample: bool = True):
        self.monitor = None
        self.idle_w: Optional[float] = None
        self._open: list[str] = []
        self.sampler: Optional[GpuSampler] = None
        self._windows: Dict[str, dict] = {}
        if not enabled:
            return
        try:
            import torch
            from zeus.monitor import ZeusMonitor
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA GPU")
            self.monitor = ZeusMonitor(gpu_indices=[torch.cuda.current_device()],
                                       cpu_indices=[],
                                       sync_execution_with="torch")
            self.idle_w = self._measure_idle(idle_seconds)
        except Exception as e:
            print(f"[energy] disabled: {e}")
            self.monitor = None
            return
        if sample:
            try:
                self.sampler = GpuSampler(torch.cuda.current_device())
            except Exception as e:
                print(f"[energy] GPU sampling off: {e}")

    @property
    def enabled(self) -> bool:
        return self.monitor is not None

    def _measure_idle(self, seconds: float) -> Optional[float]:
        if seconds <= 0:
            return None
        self.monitor.begin_window("idle")
        time.sleep(seconds)
        m = self.monitor.end_window("idle")
        return m.total_energy / max(m.time, 1e-9)

    def start(self, name: str):
        if self.monitor:
            self.monitor.begin_window(name)
            self._open.append(name)
            if self.sampler:
                self.sampler.begin()

    def stop(self, name: str) -> Optional[float]:
        """Joules in the window, or None if measurement is off."""
        if not self.monitor or name not in self._open:
            return None
        self._open.remove(name)
        joules = self.monitor.end_window(name).total_energy
        if self.sampler:
            self._windows[name] = self.sampler.end()
        return joules

    def pop_samples(self) -> Dict[str, dict]:
        """GPU utilization etc. per window since the last call, e.g. {'prefill': {...}}."""
        out, self._windows = self._windows, {}
        return out
