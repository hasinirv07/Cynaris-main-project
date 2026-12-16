"""sentiment-analysis-india source package.

Modules are grouped by responsibility:
- src.data      : dataset loading, validation, cleaning, preprocessing, splitting
- src.features  : tokenization and text encoding (Milestone 2)
- src.models    : model definitions, factory, loading (Milestone 2)
- src.training  : fine-tuning loops and checkpoints (Milestone 2)
- src.evaluation: metrics and reports (Milestone 4)
- src.inference : single and batch prediction (Milestone 4)
- src.database  : SQLite persistence (Milestone 3)
- src.utils     : logging, helpers, reproducibility
"""

__version__ = "0.1.0"
