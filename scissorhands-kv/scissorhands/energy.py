"""
Per-answer energy measurement with Zeus (https://ml.energy/zeus/).

On Volta+ GPUs (the T4 is Turing) Zeus reads NVML's cumulative hardware energy counter,
so a window's energy is an exact counter difference, not an estimate from power samples.
Zeus synchronises CUDA at window boundaries so queued kernels are attributed correctly.

* GPU energy is always measured when Zeus + a CUDA GPU are available.
* CPU/DRAM energy needs Intel RAPL (/sys/class/powercap). GCE VMs usually don't expose it,
  so it is opt-in (--energy_cpu) and silently skipped if unavailable.
* We also measure idle GPU power once at start-up so each answer can be split into
  idle (static) and dynamic energy:  dynamic_J = total_J - idle_W * seconds.

If Zeus isn't installed or there's no GPU, the meter is a no-op and records nothing.
"""
from __future__ import annotations

import time
import warnings
from typing import Dict, Optional


class EnergyMeter:
    def __init__(self, enabled: bool = True, gpu_index: Optional[int] = None,
                 measure_cpu: bool = False, idle_seconds: float = 5.0):
        self.monitor = None
        self._open: list = []
        self.idle_w: Optional[float] = None
        self.has_cpu = False
        if not enabled:
            return
        try:
            import torch
            from zeus.monitor import ZeusMonitor
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA GPU")
            gi = torch.cuda.current_device() if gpu_index is None else gpu_index
            self.monitor = ZeusMonitor(gpu_indices=[gi], cpu_indices=None if measure_cpu else [],
                                       sync_execution_with="torch")
            self.has_cpu = measure_cpu
        except Exception as e:  # zeus missing, no NVML, no RAPL permissions, ...
            if measure_cpu:
                try:  # retry GPU-only before giving up
                    from zeus.monitor import ZeusMonitor
                    import torch
                    self.monitor = ZeusMonitor(gpu_indices=[torch.cuda.current_device()], cpu_indices=[],
                                               sync_execution_with="torch")
                    warnings.warn(f"CPU/DRAM energy unavailable ({e}); measuring GPU only")
                    return self._measure_idle(idle_seconds)
                except Exception as e2:
                    e = e2
            warnings.warn(f"Zeus energy measurement disabled: {e}")
            self.monitor = None
            return
        self._measure_idle(idle_seconds)

    @property
    def enabled(self) -> bool:
        return self.monitor is not None

    def _measure_idle(self, seconds: float):
        if not self.enabled or seconds <= 0:
            return
        self.monitor.begin_window("__idle__")
        time.sleep(seconds)
        m = self.monitor.end_window("__idle__")
        self.idle_w = sum(m.gpu_energy.values()) / max(m.time, 1e-9)

    def begin(self, name: str):
        if self.enabled:
            self.monitor.begin_window(name)
            self._open.append(name)

    def end(self, name: str) -> Dict[str, float]:
        """Returns {'s', 'gpu_j', ['cpu_j', 'dram_j']} for the window, or {} if disabled."""
        if not self.enabled:
            return {}
        m = self.monitor.end_window(name)
        self._open.remove(name)
        out = {"s": m.time, "gpu_j": sum(m.gpu_energy.values())}
        if m.cpu_energy:
            out["cpu_j"] = sum(m.cpu_energy.values())
        if m.dram_energy:
            out["dram_j"] = sum(m.dram_energy.values())
        return out

    def cancel_open(self):
        """Discard windows left open by an exception (e.g. CUDA OOM) so the next answer can start."""
        for name in list(self._open):
            try:
                self.monitor.end_window(name, sync_execution=False, cancel=True)
            except Exception:
                pass
            self._open.remove(name)
