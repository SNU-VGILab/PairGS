# utils/cuda_profiler.py
import time
import torch
import os
from contextlib import contextmanager

# --------- ANSI color helpers ---------
RESET = "\033[0m"
BOLD  = "\033[1m"

def c(text, code):
    return f"\033[{code}m{text}{RESET}"

def mem_color(mb):
    if mb >= 12000:
        return 31  # red
    elif mb >= 8000:
        return 33  # yellow
    else:
        return 32  # green

def time_color(ms):
    if ms >= 50:
        return 31
    elif ms >= 20:
        return 33
    else:
        return 36  # cyan


def _env_truthy(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default).strip().lower()
    return value in {"1", "true", "yes", "on"}

# --------- Pretty CUDA block ---------
@contextmanager
def cuda_block(
    name: str = "block",
    *,
    reset_peak: bool = True,
    sync: bool = True,
    show_cpu: bool = False,
    enabled: bool | None = None,
):
    if enabled is None:
        enabled = _env_truthy("CUDA_BLOCK", "0")

    if not enabled:
        yield
        return

    use_cuda = torch.cuda.is_available()

    if use_cuda and sync:
        torch.cuda.synchronize()

    if use_cuda and reset_peak:
        torch.cuda.reset_peak_memory_stats()

    wall_t0 = time.perf_counter()

    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()

    try:
        yield
    finally:
        if use_cuda:
            end.record()
            end.synchronize()
            gpu_ms = start.elapsed_time(end)

            if sync:
                torch.cuda.synchronize()

            peak_alloc = torch.cuda.max_memory_allocated() / 1024**2
            peak_resv  = torch.cuda.max_memory_reserved() / 1024**2
            end_alloc  = torch.cuda.memory_allocated() / 1024**2
        else:
            gpu_ms = float("nan")
            peak_alloc = peak_resv = end_alloc = 0.0

        wall_ms = (time.perf_counter() - wall_t0) * 1000.0
        wall_s = wall_ms / 1000.0

        name_str = c(f"[{name:<16}]", 35)  # magenta
        gpu_str  = c(f"{gpu_ms:7.2f} ms", time_color(gpu_ms))
        wall_str = c(f"{wall_s:7.3f} s", time_color(wall_ms))
        peak_str = c(f"{peak_alloc:7.1f} MB", mem_color(peak_alloc))
        resv_str = c(f"{peak_resv:7.1f} MB", 90)
        end_str  = c(f"{end_alloc:7.1f} MB", 90)

        parts = [
            f"{name_str}",
            f"WALL {wall_str}",
        ]
        if use_cuda:
            parts.append(f"| GPU {gpu_str}")
        if show_cpu:
            parts.append(f"| CPU+SYNC {wall_str}")

        parts += [
            f"| peak {peak_str}",
            f"(resv {resv_str})",
            f"| end {end_str}",
        ]

        print(BOLD + " ".join(parts) + RESET)
