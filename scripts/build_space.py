"""Stage the Hugging Face Space: only what the app needs to run, no training code.

Usage: `python scripts/build_space.py <out_dir>` (called by `make space` / `make deploy`).
The output folder is wiped and rebuilt, then uploaded as-is with `hf upload --delete`.
Stdlib only, so it runs without the project environment.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Inference side of the package: numpy, cv2, onnxruntime and stdlib only (see CLAUDE.md).
PACKAGE_MODULES = ("__init__.py", "config.py", "preprocess.py", "segment.py", "predictor.py")
MODEL_FILES = ("model.onnx", "classes.json")

# gradio, spaces and torch come preinstalled on ZeroGPU; numpy is left to their pin.
REQUIREMENTS = """\
onnxruntime==1.32.0
opencv-python-headless==5.1.0.95
"""

# Kept in the build so `hf upload --delete="*"` does not remove the Space's LFS rules.
GITATTRIBUTES = "*.onnx filter=lfs diff=lfs merge=lfs -text\n"

SPACE_README = """\
---
title: EMNIST Word Recognizer
emoji: ✍️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Escreva uma palavra; uma CNN treinada no EMNIST a lê
---

# Reconhecimento de palavras manuscritas

POC do Desafio Final do Bootcamp Arquiteto de Deep Learning (XP Educação). Escreva uma palavra
no quadro: a app separa as letras com OpenCV, classifica cada uma com uma CNN treinada no
EMNIST Balanced (rodando em ONNX na CPU) e monta a palavra.

Este Space é gerado a partir do repositório no GitHub por `make deploy`. Não edite aqui.
"""


def build(out: Path) -> list[str]:
    """Rebuild `out` with the Space files and return their relative paths, sorted."""
    if out.exists():
        shutil.rmtree(out)
    (out / "emnist_ocr").mkdir(parents=True)
    (out / "models").mkdir()

    shutil.copy2(ROOT / "app" / "app.py", out / "app.py")
    for name in PACKAGE_MODULES:
        shutil.copy2(ROOT / "src" / "emnist_ocr" / name, out / "emnist_ocr" / name)
    for name in MODEL_FILES:
        shutil.copy2(ROOT / "models" / name, out / "models" / name)
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(SPACE_README)
    (out / ".gitattributes").write_text(GITATTRIBUTES)

    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/build_space.py <out_dir>")
    for path in build(Path(sys.argv[1])):
        print(path)


if __name__ == "__main__":
    main()
