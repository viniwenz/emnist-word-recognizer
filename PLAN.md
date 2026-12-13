# PLAN.md

Fases do projeto. Marcar `[x]` ao concluir. Contexto e regras em `CLAUDE.md`.

## Fase 0. Setup
- [x] `pyproject.toml` com extras `train` e `app`, grupo `dev`
- [x] `uv sync --all-extras` funcionando
- [x] Estrutura `src/emnist_ocr/`, `app/`, `notebooks/`, `models/`, `reports/`, `tests/`
- [x] `config.py` com paths e constantes
- [x] `Makefile` com alvos: `setup`, `lint`, `test`, `train`, `evaluate`, `export`, `app`, `deploy`
- [x] `uv run pytest` roda (mesmo sem testes)

## Fase 1. Smoke test do export
- [x] Construir a CNN do enunciado sem treinar
- [x] Exportar para ONNX (export nativo do Keras 3, opset 15)
- [x] Comparar saída Keras vs `onnxruntime` no mesmo input (diferença < 1e-5) — medido ~1e-8
- [x] Se falhar: decidir migração para PyTorch e atualizar `CLAUDE.md` — não foi necessário

## Fase 2. Dados
- [x] `data.py`: carregar EMNIST Balanced (train/test), corrigir orientação, normalizar
- [x] Mapeamento índice -> caractere (47 classes) em `config.py` (`CLASSES`)
- [x] Notebook: grade de amostras por classe, distribuição das classes

## Fase 3. Baseline
- [x] `model.py`: arquitetura do enunciado (`baseline`)
- [x] `train.py`: treino com validação, early stopping, salva `models/baseline.keras`
- [x] Notebook: curvas de loss/accuracy
- [x] Accuracy de teste registrada (esperado ~87-88%) — **86,88%** (época 13 de 16)

## Fase 4. Avaliação
- [x] `evaluate.py`: accuracy, precision/recall (macro e por classe), matriz de confusão
- [x] Top-N pares de classes mais confundidos
- [x] Notebook: matriz 47x47, tabela de pares, exemplos de erros
- [x] Respostas às perguntas (1) e (2) em markdown — 55% dos erros em 6 grupos de sósias

## Fase 5. Modelo melhorado (opcional)
- [x] `improved`: ReLU, BatchNorm, Dropout
- [x] Data augmentation leve (rotação, shift, zoom, espessura)
- [x] Comparação baseline vs improved no notebook
- [x] Escolher modelo final — **improved, 88,95%** (época 21 de 26)

## Fase 6. Inferência
- [x] `export.py`: modelo final -> `models/model.onnx` + `models/classes.json`
- [x] `preprocess.py`: canvas RGBA -> máscara -> crop -> 28x28 estilo EMNIST
- [x] `segment.py`: contornos, filtro de ruído, merge de boxes sobrepostas, ordenação
- [x] `predictor.py`: carregar ONNX, prever lote de letras, top-k, palavra
- [x] Modo só letras no `predictor` (descarta dígitos; desfaz 0/O, 1/I/L, 9/q/g — devlog 19)
- [x] Testes com palavras sintéticas montadas a partir de letras do EMNIST — **93,4% por letra,
      69,8% de palavras** (32,2% sem o modo só letras)
- [x] Notebook: demo do pipeline em imagens de palavras

## Fase 7. App
- [x] `app/app.py`: Sketchpad, botão, palavra, recortes por letra, top-3 por letra
- [x] Placeholder `@spaces.GPU` (exigência do ZeroGPU)
- [x] Instrução na UI: letras separadas, letra de forma
- [x] Roda local com `make app` — testado desenhando à mão

## Fase 8. Deploy
- [x] `make deploy`: monta pasta temporária (app.py, requirements.txt, pacote de inferência,
      models/) e roda `hf upload --delete`
- [x] Testar em aba anônima
- [x] GitHub Action de deploy com secret `HF_TOKEN`

## Fase 9. Entrega
- [x] README: objetivo, resultados, como reproduzir, links (GitHub, Space)
- [x] Notebook executado do zero com outputs salvos (links, `RETRAIN`, conclusão)
- [x] Print da app no README (`docs/demo.png`)
- [x] Checklist do enunciado revisado
