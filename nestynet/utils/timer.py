import torch
import time

class _Timer:
    def __init__(self, device):
        self.device = device
        self.ms     = None

    def __enter__(self):
        if self.device.type == "cuda":
            self._start = torch.cuda.Event(enable_timing=True)
            self._end   = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            self._start.record()
        else:
            self._tic = time.perf_counter()
        return self                 # object handed to “as t”

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.device.type == "cuda":
            self._end.record();  torch.cuda.synchronize()
            self.ms = self._start.elapsed_time(self._end)
        else:
            self.ms = 1e3 * (time.perf_counter() - self._tic)
        return False                # don't suppress exceptions
