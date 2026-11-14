"""GPU energy per answer, measured with Zeus.

On Volta and newer (the T4 is Turing, which counts) Zeus reads NVML's cumulative
energy counter, so a window is an exact counter difference rather than an estimate
from power samples. Idle power is measured once at start-up so each answer can be
split into static and dynamic energy.

No GPU or no Zeus means the meter is a no-op and everything stays None.
"""

from __future__ import annotations

import time
from typing import Optional


class EnergyMeter:
    def __init__(self, enabled: bool = True, idle_seconds: float = 5.0):
        self.monitor = None
        self.idle_w: Optional[float] = None
        self._open: list[str] = []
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

    def stop(self, name: str) -> Optional[float]:
        """Joules in the window, or None if measurement is off."""
        if not self.monitor or name not in self._open:
            return None
        self._open.remove(name)
        return self.monitor.end_window(name).total_energy
