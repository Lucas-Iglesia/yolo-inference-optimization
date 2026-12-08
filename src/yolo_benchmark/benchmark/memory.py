"""Allocator measurements; these are NOT total ONNX Runtime/TensorRT GPU peaks."""
import torch


class MemoryTracker:
    def __init__(self, device):
        self.device = torch.device(device)
        self.samples = []

    def start(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.baseline = torch.cuda.memory_allocated(self.device)

    def finish(self):
        if self.device.type != "cuda":
            self.samples.append({"available": False, "reason": "CUDA allocator metrics require CUDA"})
            return
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        self.samples.append({
            "available": True,
            "torch_baseline_allocated_bytes": self.baseline,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "device_used_bytes_after_measurement": total - free,
        })

    def report(self):
        return {"scope": "PyTorch allocator only; excludes ONNX Runtime and TensorRT internal allocations. "
                "Device usage is an end-of-repetition snapshot across all processes, not a peak.",
                "repetitions": self.samples}
