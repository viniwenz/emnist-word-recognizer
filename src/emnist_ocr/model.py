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
