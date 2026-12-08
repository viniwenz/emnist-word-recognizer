"""Gradio app: draw a word, the CNN reads it letter by letter.

Imports only the inference side of `emnist_ocr` (numpy, cv2, onnxruntime): no TensorFlow.
Run locally with `make app`. On Hugging Face Spaces this file runs as the Space entry point,
with `emnist_ocr/` and `models/` copied next to it (Phase 8).
"""

from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from emnist_ocr import config, predictor

try:  # only installed on Hugging Face ZeroGPU Spaces
    import spaces
except ImportError:
    spaces = None

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models" if (HERE / "models").exists() else config.MODELS_DIR
CANVAS_SIZE = (1200, 400)  # width, height: room for a word, not a single letter
BRUSH_SIZE = 14
BOX_COLOR = (37, 125, 224)
CROP_PREVIEW = 112  # 28x28 inputs shown 4x larger

INSTRUCTIONS = """
# Reconhecimento de palavras manuscritas

Escreva uma palavra no quadro e clique em **Reconhecer**. Cada letra é recortada e lida por uma
CNN treinada no EMNIST Balanced.

**Para funcionar bem:** letra de forma, **letras separadas** (sem encostar uma na outra) e
só letras, sem números. A palavra sai em minúsculas: o EMNIST junta maiúscula e minúscula de
15 letras parecidas (`c`/`C`, `o`/`O`, `s`/`S`...), então a caixa não é confiável.
"""

session, classes = predictor.load_model(MODELS_DIR / "model.onnx", MODELS_DIR / "classes.json")


if spaces is not None:

    @spaces.GPU
    def _zerogpu_placeholder() -> None:
        """Never called. ZeroGPU refuses to start a Space without one @spaces.GPU function;
        inference runs on CPU so visitors do not spend their GPU quota."""


def draw_boxes(image: np.ndarray, result: predictor.Recognition) -> np.ndarray:
    """RGB copy of the canvas with each letter's box and position number."""
    out = np.ascontiguousarray(image[..., :3])
    for i, letter in enumerate(result.letters, start=1):
        x, y, w, h = letter.box
        cv2.rectangle(out, (x, y), (x + w, y + h), BOX_COLOR, 3)
        cv2.putText(out, str(i), (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1, BOX_COLOR, 2)
    return out


def letter_gallery(result: predictor.Recognition) -> list[tuple[np.ndarray, str]]:
    """The exact 28x28 model input of each letter, enlarged, captioned with the top-1."""
    items = []
    for i, letter in enumerate(result.letters, start=1):
        img = (letter.image[..., 0] * 255).astype(np.uint8)
        img = cv2.resize(img, (CROP_PREVIEW, CROP_PREVIEW), interpolation=cv2.INTER_NEAREST)
        char, prob = letter.top[0]
        items.append((img, f"{i}: {char} ({prob:.0%})"))
    return items


def top3_table(result: predictor.Recognition) -> list[list[str]]:
    """Top-3 per letter with the raw EMNIST class: `Q` and `q` are different classes, while
    `O` stands for both `o` and `O`. Only the word is lowercased."""
    return [
        [str(i), *(f"{c} ({p:.0%})" for c, p in letter.top)]
        for i, letter in enumerate(result.letters, start=1)
    ]


def recognize_canvas(editor: dict | None):
    """Sketchpad value -> (word, canvas with boxes, letter gallery, top-3 table)."""
    image = None if editor is None else editor.get("composite")
    if image is None:
        return "", None, [], []
    result = predictor.recognize(image, session, classes)
    if not result.letters:
        return "(nenhuma letra encontrada)", None, [], []
    return result.word, draw_boxes(image, result), letter_gallery(result), top3_table(result)


with gr.Blocks(title="Reconhecimento de palavras manuscritas") as demo:
    gr.Markdown(INSTRUCTIONS)
    canvas = gr.Sketchpad(
        type="numpy",
        image_mode="RGBA",
        canvas_size=CANVAS_SIZE,
        fixed_canvas=True,
        brush=gr.Brush(default_size=BRUSH_SIZE, colors=["#000000"], color_mode="fixed"),
        layers=False,
        transforms=(),
        sources=(),
        label="Escreva aqui",
    )
    button = gr.Button("Reconhecer", variant="primary")
    word = gr.Textbox(label="Palavra reconhecida", interactive=False, elem_id="word")
    with gr.Row():
        boxes = gr.Image(label="Letras encontradas", interactive=False)
        gallery = gr.Gallery(
            label="O que o modelo vê (28x28) e a letra escolhida", columns=8, height="auto"
        )
    table = gr.Dataframe(
        headers=["#", "1º", "2º", "3º"],
        label="Top-3 por letra (classes do EMNIST: maiúscula = as duas caixas)",
        interactive=False,
    )
    button.click(recognize_canvas, inputs=canvas, outputs=[word, boxes, gallery, table])


if __name__ == "__main__":
    demo.launch(css="#word textarea { font-size: 2rem; font-weight: 600; }")
