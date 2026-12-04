"""Device selection and the GPU batch-size probe used by --batch-size auto.

Taken unchanged from Project 1 (codewithlaurin/I.BA_NLP.H2601, commit 2dd80d9), keeping only
what Project 2 uses; the word-ID batching code was removed.
"""

from collections.abc import Callable

import torch


def select_device() -> torch.device:
    """Prefer CUDA, then Apple's MPS GPU, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _largest_fitting_size(fits: Callable[[int], bool], limit: int) -> int:
    """Find the largest successful size by doubling, then binary search."""
    if not fits(1):
        raise RuntimeError("One complete example does not fit with the memory margin")
    low = 1
    while low < limit:
        high = min(low * 2, limit)
        if not fits(high):
            break
        low = high
    else:
        return low
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


def find_largest_batch_size(
    make_batch: Callable[[int], object],
    device: torch.device | str,
    limit: int,
    *,
    memory_margin: float = 0.2,
    probe_step: Callable[[object], object] | None = None,
) -> int:
    """Return the largest size whose make_batch(size) and probe_step fit on a GPU.

    make_batch must build a worst-case batch directly on the device. Memory
    already allocated when this function starts (e.g. a disposable model) is
    the baseline; everything the batch and probe_step add counts against
    (1 - memory_margin) of the free memory. CUDA uses peak reserved memory.
    MPS checks driver memory against its recommended working set and
    additionally reduces the successful batch size by memory_margin, since
    MPS does not expose the same peak-memory statistic.
    """
    device = torch.device(device)
    if not 0 <= memory_margin < 1:
        raise ValueError("memory_margin must be between 0 (inclusive) and 1")
    if limit < 1:
        raise ValueError("Batch size limit must be positive")
    if device.type not in ("cuda", "mps"):
        raise ValueError("Automatic sizing supports CUDA or MPS")
    backend = torch.cuda if device.type == "cuda" else torch.mps
    backend.empty_cache()
    if device.type == "cuda":
        free_memory, _ = torch.cuda.mem_get_info(device)
        baseline = torch.cuda.memory_reserved(device)
    else:
        baseline = torch.mps.driver_allocated_memory()
        free_memory = max(0, torch.mps.recommended_max_memory() - baseline)
    budget = free_memory * (1 - memory_margin)

    def fits(size: int) -> bool:
        batch = result = None
        try:
            backend.empty_cache()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch = make_batch(size)
            if probe_step is not None:
                result = probe_step(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                used = torch.cuda.max_memory_reserved(device) - baseline
            else:
                torch.mps.synchronize()
                used = torch.mps.driver_allocated_memory() - baseline
            return used <= budget
        except RuntimeError as error:
            if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
                return False
            raise
        finally:
            batch = result = None
            backend.empty_cache()

    largest = _largest_fitting_size(fits, limit)
    if device.type == "mps":
        largest = max(1, int(largest * (1 - memory_margin)))
    # Recheck the selected size after cleanup, since free GPU memory can change.
    if not fits(largest):
        raise RuntimeError("Available GPU memory changed during batch-size selection")
    return largest
