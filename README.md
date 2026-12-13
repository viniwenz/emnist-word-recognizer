# EMNIST Word Recognizer

Escreva uma palavra à mão e uma CNN treinada no EMNIST a lê, letra por letra.

**[Testar a app no Hugging Face Spaces](https://huggingface.co/spaces/viniwenz/emnist-word-recognizer)**
(público, sem login)

![App reconhecendo uma palavra escrita à mão](docs/demo.png)

Desafio Final do Bootcamp Arquiteto de Deep Learning (XP Educação, Prof. Pedro Calais): uma
prova de conceito que cobre o ciclo completo, de treino e avaliação a inferência, interface e
deploy. A análise completa está no notebook
[`notebooks/desafio_final.ipynb`](notebooks/desafio_final.ipynb).

## Como funciona

1. **Canvas.** O usuário escreve a palavra num quadro (Gradio `Sketchpad`).
2. **Segmentação (OpenCV).** Threshold, `findContours`, `boundingRect`. Caixas que se
   sobrepõem no eixo x são unidas (o pingo do `i`), ruído é descartado e as letras são
   ordenadas da esquerda para a direita.
3. **Pré-processamento.** Cada recorte vira um 28x28 no estilo do EMNIST: espessura do traço
   ajustada, maior lado em 22 px mantendo a proporção, centralizado, borda suavizada.
4. **Classificação.** A CNN (exportada para ONNX) classifica cada letra; a palavra é a
   sequência das letras mais prováveis, com o top-3 de cada uma na tela.

## Resultados

Teste do EMNIST Balanced (18.800 imagens, 47 classes):

| Modelo | Accuracy | Precision (macro) | Recall (macro) |
|---|---|---|---|
| Baseline (CNN do enunciado, literal) | 86,9% | 87,0% | 86,9% |
| Improved (mesmo esqueleto + ReLU, BatchNorm, Dropout, augmentation) | **89,0%** | 89,9% | 88,9% |

Pipeline completo em 400 palavras sintéticas montadas com letras do teste:
**93,4% por letra, 69,8% por palavra**.

**Onde o modelo erra.** 55% dos erros ficam em seis grupos de caracteres que são iguais no
papel: `1`/`I`/`L`, `9`/`q`/`g`, `F`/`f`, `0`/`O`, `2`/`Z` e `5`/`S`. Como a app só aceita
letras, ela descarta os dígitos na hora de decidir, o que leva o acerto de palavras de 32%
para 70% sem retreinar.

## Limitações

- **Letras separadas e de forma.** A segmentação é por contorno: letras encostadas ou
  cursivas viram uma caixa só.
- **Saída em minúsculas.** O Balanced junta maiúscula e minúscula de 15 letras parecidas
  (`c`/`C`, `o`/`O`, `s`/`S`...), então a caixa da letra não é confiável.
- **Sem dicionário.** Cada letra é lida de forma independente; não há modelo de linguagem
  corrigindo a palavra.

## Arquitetura do projeto

- **Treino em Keras, inferência em ONNX.** O modelo roda com `onnxruntime` na CPU; a app não
  depende de TensorFlow.
- **Um só pré-processamento.** Notebook, testes e app usam as mesmas funções do pacote
  `emnist_ocr`, o que garante que a app vê as letras como o modelo viu no treino.

```
src/emnist_ocr/   pacote: dados, modelos, treino, avaliação, export, pré-processamento,
                  segmentação, predição
app/app.py        app Gradio
notebooks/        notebook de entrega (treino, avaliação, análise, pipeline)
models/           model.onnx e classes.json
reports/          métricas, históricos e matrizes geradas
docs/devlog.md    decisões e aprendizados ao longo do projeto
```

## Como reproduzir

Requer Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
make setup            # instala dependências (treino, app e dev)
make train            # treina o baseline (~10 min em CPU)
make train-improved   # treina o modelo melhorado (~25 min em CPU)
make evaluate         # métricas e matriz de confusão em reports/ (MODEL=improved para o outro)
make export           # modelo final -> models/model.onnx
make test             # testes
make app              # app local em http://localhost:7860
```

O dataset (~1,2 GB) é baixado pelo `tensorflow-datasets` no primeiro treino. O notebook lê os
arquivos que esses comandos gravam em `reports/`; com `RETRAIN = True` (seção 2.2) ele treina
por conta própria.

O deploy é automático: cada merge na `main` publica o Space pela GitHub Action
(`.github/workflows/deploy.yml`).
