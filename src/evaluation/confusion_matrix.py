"""Confusion matrix computation and visualisation."""

from __future__ import annotations

from pathlib import Path


def compute_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    """Build a nested counts matrix: matrix[true][predicted]."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    matrix = {true: {predicted: 0 for predicted in labels} for true in labels}
    for true, predicted in zip(y_true, y_pred):
        if true not in matrix or predicted not in labels:
            raise ValueError(f"Unexpected label pair ({true!r}, {predicted!r})")
        matrix[true][predicted] += 1
    return matrix


def normalise_confusion_matrix(matrix: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Row-normalise a confusion matrix so each true-label row sums to 1."""
    normalised = {}
    for true, row in matrix.items():
        total = sum(row.values())
        normalised[true] = {predicted: (count / total if total else 0.0) for predicted, count in row.items()}
    return normalised


def save_confusion_matrix_png(
    matrix: dict[str, dict[str, int]],
    labels: list[str],
    output_path: str | Path,
) -> Path | None:
    """Render the confusion matrix heatmap to PNG; returns None when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - dependency guard
        return None

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6, 5))
    ticks = range(len(labels))
    data = [[matrix[true][predicted] for predicted in labels] for true in labels]
    image = axis.imshow(data, cmap="Blues")
    axis.set_xticks(list(ticks))
    axis.set_yticks(list(ticks))
    axis.set_xticklabels(labels)
    axis.set_yticklabels(labels)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Confusion matrix")
    for row_index in ticks:
        for column_index in ticks:
            axis.text(
                column_index,
                row_index,
                str(data[row_index][column_index]),
                ha="center",
                va="center",
            )
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return target
