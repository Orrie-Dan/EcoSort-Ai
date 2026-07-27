"""Training orchestration utilities for EcoSort AI."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras
from tqdm.auto import tqdm

from src.preprocessing.augmentation import AugmentationConfig, augment_image
from src.preprocessing.preprocessing import PreprocessConfig, normalize_image, resize_image


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for a training run."""

    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 1e-3
    seed: int = 42
    early_stopping_patience: int = 4
    reduce_lr_patience: int = 2
    use_augmentation: bool = True


def _fast_numpy_augment(
    image: np.ndarray,
    config: AugmentationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply cheap NumPy augmentations suitable for CPU training loops.

    Includes horizontal flip and brightness jitter. Heavier PIL geometric
    transforms remain available via :func:`augment_image` for demos.
    """
    out = image
    if rng.random() < config.horizontal_flip_prob:
        out = np.fliplr(out)
    if config.brightness_range > 0:
        factor = 1.0 + float(rng.uniform(-config.brightness_range, config.brightness_range))
        out = np.clip(out.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return out


class EcoSortSequence(keras.utils.PyDataset):
    """Keras dataset with an in-memory RGB cache for faster epochs.

    Images are decoded and resized once during construction. Augmentation (when
    enabled) and normalisation run from the cache so disk I/O is not repeated
    every epoch.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        class_names: list[str],
        preprocess_config: PreprocessConfig,
        batch_size: int = 32,
        shuffle: bool = True,
        augment: bool = False,
        augmentation_config: AugmentationConfig | None = None,
        seed: int = 42,
        cache_images: bool = True,
        fast_augment: bool = True,
        shared_cache: dict[str, np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.frame = frame.reset_index(drop=True)
        self.class_names = list(class_names)
        self.class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
        self.preprocess_config = preprocess_config
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.fast_augment = fast_augment
        self.augmentation_config = augmentation_config or AugmentationConfig()
        self.seed = seed
        self._epoch = 0
        self.indices = np.arange(len(self.frame))
        self._labels = np.array(
            [self.class_to_index[str(name)] for name in self.frame["class_name"]],
            dtype=np.int32,
        )
        self._paths = self.frame["path"].astype(str).tolist()
        self._shared_cache = shared_cache if shared_cache is not None else {}
        if cache_images:
            self._populate_cache()
        self.on_epoch_end()

    def _decode_resized(self, path: str) -> np.ndarray:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        resized = resize_image(
            rgb,
            self.preprocess_config.image_size,
            self.preprocess_config.resize_mode,
        )
        return np.asarray(resized, dtype=np.uint8)

    def _populate_cache(self) -> None:
        """Decode missing paths into the shared cache."""
        missing = [path for path in self._paths if path not in self._shared_cache]
        for path in tqdm(missing, desc="Caching images", leave=False):
            self._shared_cache[path] = self._decode_resized(path)

    def __len__(self) -> int:
        return int(np.ceil(len(self.frame) / self.batch_size))

    def __getitem__(self, batch_index: int) -> tuple[np.ndarray, np.ndarray]:
        start = batch_index * self.batch_size
        end = min(start + self.batch_size, len(self.frame))
        batch_indices = self.indices[start:end]

        images: list[np.ndarray] = []
        labels: list[int] = []
        for row_idx in batch_indices:
            idx = int(row_idx)
            path = self._paths[idx]
            if path in self._shared_cache:
                array = self._shared_cache[path].copy()
            else:
                array = self._decode_resized(path)

            if self.augment:
                rng = np.random.default_rng(self.seed + self._epoch * 100_000 + idx)
                if self.fast_augment:
                    array = _fast_numpy_augment(array, self.augmentation_config, rng)
                else:
                    pil_img = augment_image(
                        Image.fromarray(array),
                        self.augmentation_config,
                        seed=self.seed + self._epoch * 100_000 + idx,
                    )
                    array = np.asarray(pil_img, dtype=np.uint8)

            tensor = normalize_image(array, self.preprocess_config.normalize_mode)
            images.append(tensor)
            labels.append(int(self._labels[idx]))

        x_batch = np.stack(images, axis=0).astype(np.float32, copy=False)
        y_batch = keras.utils.to_categorical(labels, num_classes=len(self.class_names))
        return x_batch, y_batch

    def on_epoch_end(self) -> None:
        self._epoch += 1
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(self.indices)


def compile_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    num_classes: int | None = None,
) -> keras.Model:
    """Compile a classifier with Adam and categorical cross-entropy."""
    del num_classes  # retained for API compatibility
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def default_callbacks(
    checkpoint_path: Path | None = None,
    patience: int = 4,
    reduce_lr_patience: int = 2,
) -> list[keras.callbacks.Callback]:
    """Build early-stopping and LR-schedule callbacks."""
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            restore_best_weights=True,
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
            )
        )
    return callbacks


def train_model(
    model: keras.Model,
    train_sequence: EcoSortSequence,
    val_sequence: EcoSortSequence,
    config: TrainConfig | None = None,
    checkpoint_path: Path | None = None,
    verbose: int = 1,
) -> tuple[keras.Model, dict[str, Any], float]:
    """Fit ``model`` and return ``(model, history_dict, train_seconds)``."""
    cfg = config or TrainConfig()
    callbacks = default_callbacks(
        checkpoint_path=checkpoint_path,
        patience=cfg.early_stopping_patience,
        reduce_lr_patience=cfg.reduce_lr_patience,
    )

    started = time.perf_counter()
    history = model.fit(
        train_sequence,
        validation_data=val_sequence,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed = time.perf_counter() - started
    history_dict = {key: [float(v) for v in values] for key, values in history.history.items()}
    history_dict["train_seconds"] = elapsed
    history_dict["config"] = asdict(cfg)
    return model, history_dict, elapsed


def make_sequences(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    class_names: list[str],
    preprocess_config: PreprocessConfig,
    train_config: TrainConfig,
    augmentation_config: AugmentationConfig | None = None,
    shared_cache: dict[str, np.ndarray] | None = None,
    cache_test: bool = False,
) -> dict[str, EcoSortSequence]:
    """Create train/val/test Keras sequences from split frames.

    Args:
        shared_cache: Optional mutable path→RGB cache shared across splits
            to avoid duplicating decoded images in memory.
        cache_test: If False, the test split is not fully cached (saves RAM).
    """
    cache = shared_cache if shared_cache is not None else {}
    common = dict(
        class_names=class_names,
        preprocess_config=preprocess_config,
        batch_size=train_config.batch_size,
        augmentation_config=augmentation_config,
        seed=train_config.seed,
        shared_cache=cache,
    )
    return {
        "train": EcoSortSequence(
            train_df,
            shuffle=True,
            augment=train_config.use_augmentation,
            cache_images=True,
            **common,
        ),
        "val": EcoSortSequence(
            val_df,
            shuffle=False,
            augment=False,
            cache_images=True,
            **common,
        ),
        "test": EcoSortSequence(
            test_df,
            shuffle=False,
            augment=False,
            cache_images=cache_test,
            **common,
        ),
    }
