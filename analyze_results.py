
"""
Analyze ConvNeXtCNN experimental results across four cell lines
and five cross-validation folds.

Generates summary tables, performance comparisons, training curves,
and training-time figures without retraining any models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Paths relative to the repository.
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT.parent / "experimental_results" / "dl_results"
OUTPUT_DIR = ROOT / "analysis_output"

CELL_LINES = ["GM12878", "K562", "IMR-90", "HepG2"]
FOLDS = range(5)


def load_results():
    """Load training histories and held-out test metrics."""
    records = []
    histories = []

    for cell in CELL_LINES:
        for fold in FOLDS:
            prefix = f"{cell}_fold{fold}"

            train_file = RESULTS_DIR / f"{prefix}_metrics.csv"
            test_file = RESULTS_DIR / f"{prefix}_test_metrics.csv"

            history = pd.read_csv(train_file)
            test = pd.read_csv(test_file).iloc[0]

            history["cell_line"] = cell
            history["fold"] = fold
            histories.append(history)

            records.append({
                "cell_line": cell,
                "fold": fold,
                "epochs": len(history),
                "test_pearson": test["test_pearson"],
                "test_loss": test["test_loss"],
                "best_val_loss": test["best_val_loss"],
                "training_hours": history["epoch_seconds"].sum() / 3600
            })

    return pd.DataFrame(records), pd.concat(histories, ignore_index=True)


def summarize_results(results):
    """Calculate mean and sample standard deviation across folds."""
    return results.groupby("cell_line").agg(
        folds=("fold", "count"),
        mean_pearson=("test_pearson", "mean"),
        std_pearson=("test_pearson", "std"),
        mean_test_loss=("test_loss", "mean"),
        std_test_loss=("test_loss", "std"),
        mean_training_hours=("training_hours", "mean"),
        std_training_hours=("training_hours", "std")
    ).reindex(CELL_LINES)


def save_figure(fig, filename):
    """Save high-resolution figures suitable for the poster."""
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def plot_test_performance(results, summary):
    """Compare held-out Pearson correlation across cell lines."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CELL_LINES))

    ax.bar(
        x,
        summary["mean_pearson"],
        yerr=summary["std_pearson"],
        capsize=5,
        alpha=0.75,
        label="Mean ± SD"
    )

    for i, cell in enumerate(CELL_LINES):
        values = results.loc[
            results["cell_line"] == cell, "test_pearson"
        ]

        ax.scatter(
            np.linspace(i - 0.12, i + 0.12, len(values)),
            values,
            color="black",
            s=22,
            zorder=3
        )

        ax.text(
            i,
            summary.loc[cell, "mean_pearson"] + 0.035,
            f"{summary.loc[cell, 'mean_pearson']:.4f}",
            ha="center"
        )

    ax.set_xticks(x, CELL_LINES)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Test Pearson correlation")
    ax.set_title("ConvNeXtCNN: Five-Fold Test Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "test_pearson_comparison.png")


def plot_loss_curves(histories):
    """Plot mean training and validation loss across folds."""
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7), sharex=True
    )

    for ax, cell in zip(axes.flat, CELL_LINES):
        subset = histories[histories["cell_line"] == cell]
        grouped = subset.groupby("epoch")

        for metric, label in [
            ("train_loss", "Training loss"),
            ("val_loss", "Validation loss")
        ]:
            mean = grouped[metric].mean()
            std = grouped[metric].std()

            ax.plot(mean.index, mean.values, marker="o", label=label)
            ax.fill_between(
                mean.index,
                (mean - std).values,
                (mean + std).values,
                alpha=0.15
            )

        ax.set_title(cell)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Poisson NLL loss")
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle("Training and Validation Loss Across Five Folds")
    save_figure(fig, "loss_curves.png")


def plot_pearson_curves(histories):
    """Plot mean validation Pearson correlation by epoch."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for cell in CELL_LINES:
        subset = histories[histories["cell_line"] == cell]
        grouped = subset.groupby("epoch")["val_pearson"]

        mean = grouped.mean()
        std = grouped.std()

        ax.plot(
            mean.index,
            mean.values,
            marker="o",
            label=cell
        )

        ax.fill_between(
            mean.index,
            (mean - std).values,
            (mean + std).values,
            alpha=0.12
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Pearson correlation")
    ax.set_title("Validation Performance Across Training Epochs")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "validation_pearson_curves.png")


def plot_training_times(summary):
    """Compare average recorded training duration per fold."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        CELL_LINES,
        summary["mean_training_hours"],
        yerr=summary["std_training_hours"],
        capsize=5
    )

    ax.set_ylabel("Training time per fold (hours)")
    ax.set_title("ConvNeXtCNN Training Cost")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "training_time_comparison.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results, histories = load_results()
    summary = summarize_results(results)

    results.to_csv(
        OUTPUT_DIR / "all_fold_results.csv", index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "cell_line_summary.csv"
    )

    plot_test_performance(results, summary)
    plot_loss_curves(histories)
    plot_pearson_curves(histories)
    plot_training_times(summary)

    print("\nCONVNEXTCNN EXPERIMENTAL RESULTS\n")
    print(summary.round(4).to_string())

    print(f"\nTotal experimental runs: {len(results)}")
    print(
        f"Total recorded training hours: "
        f"{results['training_hours'].sum():.2f}"
    )
    print(f"\nResults and figures saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
