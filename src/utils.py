"""Các tiện ích dùng chung cho toàn dự án NLP_KG:
- Cố định random seed để tái lập thực nghiệm (reproducibility).
- Ghi nhận cấu hình phần cứng (CPU/GPU/VRAM), đếm số tham số mô hình và đo thời gian chạy.
- Lưu/đọc file JSON và vẽ biểu đồ Loss / so sánh mô hình cho báo cáo IEEE.
"""

from __future__ import annotations

import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Cố định seed ngẫu nhiên cho Python, NumPy và PyTorch (CPU + CUDA).

    Tham số:
        seed: giá trị hạt giống ngẫu nhiên (mặc định 42).
        deterministic: nếu True sẽ bật chế độ deterministic của cuDNN (chậm hơn chút nhưng tái lập chặt).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Cố định seed cho NumPy nếu đã cài đặt
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    # Cố định seed cho PyTorch nếu đã cài đặt
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_hardware_info() -> Dict[str, Any]:
    """Thu thập thông tin phần cứng hiện tại (OS, Python, CPU, GPU CUDA, VRAM) để ghi vào log thực nghiệm."""
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["cuda_version"] = torch.version.cuda
            info["gpu_count"] = torch.cuda.device_count()
            gpus = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
            info["gpus"] = gpus
    except ImportError:
        info["torch_version"] = None

    return info


def count_parameters(model: Any) -> Dict[str, Any]:
    """Đếm tổng số tham số và số tham số được huấn luyện (trainable) của mô hình PyTorch.

    Rất hữu ích để báo cáo:
    - Bài 1 (Transformer từ đầu): tổng số tham số (~45-60M cho bản baseline).
    - Bài 2 (LLM < 3B + LoRA): tổng số tham số (< 3B) vs số tham số LoRA được train (~1-2%).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_percent": round(ratio, 4),
    }


class RunTimer:
    """Context manager đo thời gian chạy (giây/phút) và đỉnh VRAM GPU (nếu có CUDA).

    Ví dụ sử dụng:
        with RunTimer() as timer:
            train_model()
        print(timer.summary())
    """

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_seconds: float = 0.0
        self.peak_vram_gb: Optional[float] = None

    def __enter__(self) -> "RunTimer":
        # Reset bộ đếm đỉnh bộ nhớ GPU trước khi bắt đầu đo
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_time = time.perf_counter()
        self.elapsed_seconds = self.end_time - self.start_time
        try:
            import torch

            if torch.cuda.is_available():
                peak_bytes = max(
                    torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
                )
                self.peak_vram_gb = round(peak_bytes / (1024**3), 3)
        except ImportError:
            self.peak_vram_gb = None

    def summary(self) -> Dict[str, Any]:
        return {
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "elapsed_minutes": round(self.elapsed_seconds / 60.0, 2),
            "peak_vram_gb": self.peak_vram_gb,
        }


def save_json(data: Any, path: Path | str) -> Path:
    """Lưu dữ liệu dict/list ra file JSON với định dạng đẹp (indent=2, hỗ trợ UTF-8)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def load_json(path: Path | str) -> Any:
    """Đọc dữ liệu từ file JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot_loss_curves(
    curves: Mapping[str, Sequence[float]],
    save_path: Path | str,
    title: str = "Training & Validation Loss",
    xlabel: str = "Epoch",
    ylabel: str = "Loss",
) -> Optional[Path]:
    """Vẽ biểu đồ đường Loss trong quá trình huấn luyện (đưa vào mục V báo cáo IEEE).

    Tham số:
        curves: dict dạng {"train_loss": [2.4, 1.8, ...], "val_loss": [2.2, 1.7, ...]}.
        save_path: đường dẫn lưu ảnh PNG/PDF (VD: results/figures/transformer_base_loss.png).
    """
    try:
        import matplotlib

        # Dùng backend Agg để vẽ và lưu ảnh không cần cửa sổ GUI (an toàn trên Kaggle/Colab/Server)
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[utils] Chưa cài matplotlib -> bỏ qua bước vẽ biểu đồ Loss.")
        return None

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7.0, 4.2))
    for label, values in curves.items():
        if not values:
            continue
        steps = list(range(1, len(values) + 1))
        plt.plot(steps, values, marker="o", linewidth=1.8, markersize=3.5, label=label)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_model_comparison(
    model_metrics: Mapping[str, Mapping[str, float]],
    metric_keys: Sequence[str] = ("micro_f1", "macro_f1", "exact_set_acc"),
    save_path: Path | str = Path("results/figures/model_comparison.png"),
    title: str = "Model Comparison on WebNLG+ 2020",
) -> Optional[Path]:
    """Vẽ biểu đồ cột nhóm so sánh các mô hình (Baseline vs Improved, Bài 1 vs Bài 2)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[utils] Chưa cài matplotlib -> bỏ qua bước vẽ biểu đồ so sánh.")
        return None

    model_names = list(model_metrics.keys())
    if not model_names or not metric_keys:
        return None

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_models = len(model_names)
    n_metrics = len(metric_keys)
    bar_width = 0.8 / max(n_metrics, 1)

    plt.figure(figsize=(max(7.0, 1.8 * n_models), 4.5))
    for m_idx, m_key in enumerate(metric_keys):
        positions = [i + (m_idx - (n_metrics - 1) / 2.0) * bar_width for i in range(n_models)]
        scores = [float(model_metrics[name].get(m_key, 0.0)) * 100.0 for name in model_names]
        bars = plt.bar(positions, scores, width=bar_width, label=m_key)
        for bar, val in zip(bars, scores):
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.xticks(range(n_models), model_names, rotation=15, ha="right")
    plt.ylim(0, 108)
    plt.ylabel("Score (%)")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
