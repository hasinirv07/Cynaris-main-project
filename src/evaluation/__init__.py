"""Evaluation package: metrics, confusion matrix, reports and the pipeline."""

from src.evaluation.classification_report import build_classification_report, report_to_markdown
from src.evaluation.confusion_matrix import compute_confusion_matrix, normalise_confusion_matrix
from src.evaluation.evaluation_pipeline import EvaluationPipeline
from src.evaluation.metrics import accuracy, classification_metrics, macro_f1

__all__ = [
    "EvaluationPipeline",
    "accuracy",
    "build_classification_report",
    "classification_metrics",
    "compute_confusion_matrix",
    "macro_f1",
    "normalise_confusion_matrix",
    "report_to_markdown",
]
