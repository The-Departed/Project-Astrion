"""Plot training metrics for SimpleTTS and Vocoder."""

from pathlib import Path
import json
import matplotlib.pyplot as plt


def _load_metrics(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _plot_simple_tts(metrics, out_path: Path):
    history = metrics["history"]
    epochs = history["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("SimpleTTS Training Metrics", fontsize=14)

    axes[0, 0].plot(epochs, history["mse_loss"], marker="o")
    axes[0, 0].set_title("MSE Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, history["mae"], marker="o", color="orange")
    axes[0, 1].set_title("MAE")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history["rmse"], marker="o", color="green")
    axes[1, 0].set_title("RMSE")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history["accuracy_proxy"], marker="o", color="red")
    axes[1, 1].set_title("Accuracy Proxy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_vocoder(metrics, out_path: Path):
    history = metrics["history"]
    epochs = history["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Vocoder Training Metrics", fontsize=14)

    axes[0, 0].plot(epochs, history["l1_loss"], marker="o")
    axes[0, 0].set_title("L1 Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, history["rmse"], marker="o", color="orange")
    axes[0, 1].set_title("RMSE")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history["snr_db"], marker="o", color="green")
    axes[1, 0].set_title("SNR (dB)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history["accuracy_proxy"], marker="o", color="red")
    axes[1, 1].set_title("Accuracy Proxy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_combined(simple_metrics, vocoder_metrics, out_path: Path):
    s = simple_metrics["history"]
    v = vocoder_metrics["history"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Combined Training Overview", fontsize=14)

    axes[0].plot(s["epoch"], s["mse_loss"], marker="o", label="SimpleTTS MSE")
    axes[0].plot(v["epoch"], v["l1_loss"], marker="o", label="Vocoder L1")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(s["epoch"], s["accuracy_proxy"], marker="o", label="SimpleTTS Acc Proxy")
    axes[1].plot(v["epoch"], v["accuracy_proxy"], marker="o", label="Vocoder Acc Proxy")
    axes[1].set_title("Accuracy Proxy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    metrics_dir = Path("outputs/simple_tts/metrics")
    simple_path = metrics_dir / "simple_tts_metrics.json"
    vocoder_path = metrics_dir / "vocoder_metrics.json"

    simple_metrics = _load_metrics(simple_path)
    vocoder_metrics = _load_metrics(vocoder_path)

    if simple_metrics is None and vocoder_metrics is None:
        raise FileNotFoundError("No metrics JSON found. Run training first.")

    plots_dir = metrics_dir / "plots"

    if simple_metrics is not None:
        out = plots_dir / "simple_tts_metrics.png"
        _plot_simple_tts(simple_metrics, out)
        print(f"✓ Saved {out}")

    if vocoder_metrics is not None:
        out = plots_dir / "vocoder_metrics.png"
        _plot_vocoder(vocoder_metrics, out)
        print(f"✓ Saved {out}")

    if simple_metrics is not None and vocoder_metrics is not None:
        out = plots_dir / "combined_metrics.png"
        _plot_combined(simple_metrics, vocoder_metrics, out)
        print(f"✓ Saved {out}")


if __name__ == "__main__":
    main()
