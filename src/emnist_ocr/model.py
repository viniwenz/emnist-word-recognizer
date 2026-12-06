"""Keras architectures. Training only: never import from inference modules."""

import keras
from keras import layers

from emnist_ocr.config import IMG_SIZE, NUM_CLASSES


def build_baseline(num_classes: int = NUM_CLASSES) -> keras.Model:
    """Reference CNN from the assignment, kept literal (tanh, 5x5 convs, padding='same')."""
    return keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image"),
            layers.Conv2D(32, 5, padding="same", activation="tanh"),
            layers.MaxPooling2D(),
            layers.Conv2D(48, 5, padding="same", activation="tanh"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 5, padding="same", activation="tanh"),
            layers.Flatten(),
            layers.Dense(512, activation="tanh"),
            layers.Dense(84, activation="tanh"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline",
    )


def build_improved(num_classes: int = NUM_CLASSES) -> keras.Model:
    """Same skeleton as the baseline (3 convs 32/48/64, dense 512/84) with modern practices.

    Changes: ReLU instead of tanh, BatchNorm after each conv/dense (before the activation),
    Dropout before and between the dense layers. Keeping the skeleton makes the comparison
    with the baseline about these practices, not about a bigger network.
    """

    def conv_block(filters: int) -> list[layers.Layer]:
        return [
            layers.Conv2D(filters, 5, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
        ]

    return keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image"),
            *conv_block(32),
            layers.MaxPooling2D(),
            *conv_block(48),
            layers.MaxPooling2D(),
            *conv_block(64),
            layers.Flatten(),
            layers.Dropout(0.4),
            layers.Dense(512, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.4),
            layers.Dense(84, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="improved",
    )
