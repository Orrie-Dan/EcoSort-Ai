"""Training package for EcoSort AI."""

from src.training.cnn_model import build_cnn_model
from src.training.evaluate import (
    evaluate_model,
    metrics_table,
    plot_confusion_matrix,
    plot_training_history,
    save_model_artifacts,
)
from src.training.trainer import (
    EcoSortSequence,
    TrainConfig,
    compile_model,
    make_sequences,
    train_model,
)
from src.training.transfer_learning import build_transfer_model, unfreeze_top_layers

__all__ = [
    "EcoSortSequence",
    "TrainConfig",
    "build_cnn_model",
    "build_transfer_model",
    "compile_model",
    "evaluate_model",
    "make_sequences",
    "metrics_table",
    "plot_confusion_matrix",
    "plot_training_history",
    "save_model_artifacts",
    "train_model",
    "unfreeze_top_layers",
]
