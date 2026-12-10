# CLAUDE.md

Contexto e regras para o Claude Code neste repositório. O progresso fica em `PLAN.md`.

## Objetivo

Desafio Final do Bootcamp Arquiteto de Deep Learning (XP Educação, Prof. Pedro Calais).
POC de reconhecimento de palavras manuscritas: o usuário desenha uma palavra num canvas,
a app segmenta as letras com OpenCV, classifica cada uma com uma CNN treinada no EMNIST
e reconstrói a palavra.

Entrega:
1. Notebook `.ipynb` executado (outputs salvos) com treino, avaliação e análise.
2. Link público de um Hugging Face Space com a app Gradio. O professor testa sem login.

Requisitos do enunciado:
- Dataset EMNIST, split **Balanced (47 classes)**.
- CNN de referência (do enunciado, em Keras): Conv(32,5x5,tanh) → MaxPool → Conv(48,5x5,tanh)
  → MaxPool → Conv(64,5x5,tanh) → Flatten → Dense(512,tanh) → Dense(84,tanh) → Dense(47,softmax).
  Todas as convs com `padding='same'`.
- Avaliar: accuracy, precision, recall, matriz de confusão.
- Responder no notebook: (1) quais letras apresentam maior confusão; (2) hipóteses que explicam.
- App: canvas para escrita, botão de reconhecer, palavra identificada, probabilidades (opcional).
- Segmentação com OpenCV (threshold, findContours, boundingRect, ordenação por x).

O framework não é exigido. Usamos Keras para manter a arquitetura do enunciado literal.

## Decisões de arquitetura

- **Treino em Keras, inferência em ONNX.** O modelo treinado é exportado para `models/model.onnx`
  e rodado com `onnxruntime` na CPU. O deploy não depende de TensorFlow.
- **Fronteira treino/inferência.** Módulos de inferência (`preprocess`, `segment`, `predictor`)
  só podem importar `numpy`, `cv2`, `onnxruntime` e stdlib. Nunca TensorFlow/Keras.
- **Mesmo pré-processamento em todo lugar.** Notebook, testes e app usam as funções do pacote
  `emnist_ocr`. Nada de copiar lógica para o notebook ou para `app.py`.
- **GitHub é a fonte de verdade.** O Space recebe só o necessário para a app, via `make deploy`
  (`hf upload`). Nunca editar o Space manualmente.

## Infra validada (Hugging Face)

- Space: `viniwenz/emnist-word-recognizer`, SDK Gradio, hardware **ZeroGPU** (CPU Basic e Docker
  exigem plano pago desde 2026; ZeroGPU é a opção grátis disponível).
- **ZeroGPU exige ao menos uma função com `@spaces.GPU` no startup**, senão o container cai com
  "No @spaces.GPU function detected during startup". Usamos uma função placeholder decorada que
  nunca é chamada. A inferência roda em CPU para não consumir quota de GPU (visitante sem login
  tem ~2 min/dia de GPU).
- `spaces`, `gradio` e `torch` já vêm instalados no ambiente ZeroGPU.
- Canvas (`gr.Sketchpad(type="numpy")`): `editor["composite"]` chega como **800x800 RGBA, uint8,
  fundo branco opaco** (alpha = 255 em tudo). Detectar tinta pelo RGB/gray, nunca pelo alpha.
  Traço padrão é grosso, o que ajuda no downscale para 28x28.
- Gradio 6 (6.33 local): `css` e `theme` vão em `demo.launch()`, não em `gr.Blocks()`. A app usa
  `canvas_size=(1200, 400)`, `fixed_canvas=True` e pincel preto fixo de 14 px; o `composite` sai
  no tamanho do canvas. `spaces` não existe local: import protegido por `try/except`.
- Deploy: `make deploy` monta `build/space/` (`scripts/build_space.py`: app, módulos de
  inferência, `models/`, `requirements.txt`, README com frontmatter, `.gitattributes`) e roda
  `hf upload ... --delete="*"` (CLI `hf` já autenticado na máquina). O `.gitattributes` vai no
  build para o `--delete` não apagar a regra de LFS do `.onnx`.
- **Python do Space é 3.10 por padrão**: o `onnxruntime` 1.32 não instala. O frontmatter fixa
  `python_version: "3.12"`. O log de run mostra um traceback "Exception ignored in
  BaseEventLoop.__del__ ... Invalid file descriptor": é ruído, a app sobe normal.
- O Space chegou a sumir da conta (dez/2026) e foi recriado com
  `hf repos create viniwenz/emnist-word-recognizer --type space --sdk gradio --public
  --flavor zero-a10g`. Conferir com `hf spaces info` antes de assumir que existe.
- Teste anônimo pela API: `gradio_client.Client(space, token=False)` chamando
  `/recognize_canvas` com `{"background", "layers", "composite"}` (arquivos via `handle_file`).
- Plano B se o HF fechar a brecha do ZeroGPU: Static Space com canvas JS + `onnxruntime-web`.

## Armadilhas conhecidas

1. **Orientação do EMNIST**: imagens vêm transpostas. Corrigir no carregamento e conferir com
   uma grade de amostras antes de treinar. **Feito na Fase 2** (`data.fix_orientation`).
   Dataset via `tensorflow-datasets` em `data/tfds/` (~1,2 GB com o zip). O download do NIST
   pode travar em silêncio: medir se o arquivo cresce e refazer se parar. O tfds precisa de
   `importlib-resources` (já no extra `train`).
2. **Paridade de pré-processamento**: não usar `cv2.resize(crop, (28,28))` direto (distorce `i`,
   `l`, `1`). Recortar, preservar proporção com o maior lado em **22 px** (medido no EMNIST, não
   os 20 do MNIST), centralizar a caixa num quadro 28x28, blur leve (σ 0,6), normalizar para
   [0,1]. Fundo preto, traço branco. **Feito na Fase 6** (`preprocess.to_emnist`, devlog 20).
3. **Espessura do traço**: depois do downscale o traço deve parecer com o do EMNIST (~2,7 px).
   `preprocess.normalize_stroke` dilata/erode antes do resize (devlog 21). Ao dilatar um
   recorte justo, fazer padding antes: `cv2.dilate` não cresce além da borda.
4. **Letras com mais de um contorno** (`i`, `j`): `RETR_EXTERNAL` gera contornos separados.
   Juntar boxes que se sobrepõem no eixo x. Filtrar ruído por área mínima.
5. **Classes fundidas no Balanced**: c/C, i/I, j/J, k/K, l/L, m/M, o/O, p/P, s/S, u/U, v/V,
   w/W, x/X, y/Y, z/Z viram uma classe só. A palavra reconstruída mistura caixas; normalizar
   para minúsculo na saída e explicar no README.
6. **Letra cursiva/ligada** não segmenta por contorno. A UI deve instruir a escrever letras
   separadas. É uma POC.
7. **Export ONNX**: `tf2onnx` costuma atrasar em relação ao TensorFlow. Validar o export com
   modelo não treinado antes de treinar (Fase 1). Se quebrar, migrar para PyTorch nessa fase.
   **Validado na Fase 1:** `model.export(path, format="onnx")` (nativo do Keras 3) funciona com
   TF 2.22 / Keras 3.16; Δ ~1e-8, opset 15. O modelo precisa ter sido **chamado** uma vez antes
   do export (`export_onnx` já faz isso). `tests/test_export.py` guarda a paridade.

## Estrutura

```
src/emnist_ocr/
  config.py      paths, IMG_SIZE, seed, mapeamento de classes        (sem deps pesadas)
  data.py        carregar EMNIST, corrigir orientação                [treino]
  model.py       arquiteturas Keras (baseline, improved)             [treino]
  train.py       treino, salva models/<nome>.keras                   [treino]
  evaluate.py    métricas, matriz, pares mais confundidos            [treino]
  export.py      keras -> onnx + classes.json                        [treino]
  preprocess.py  canvas -> máscara -> 28x28 estilo EMNIST            [inferência]
  segment.py     contornos, merge de boxes, ordenação                [inferência]
  predictor.py   onnxruntime, modo só letras, top-k, palavra         [inferência]
  synth.py       palavras sintéticas com letras do EMNIST (testes)   [inferência]
app/app.py       Gradio, importa só módulos de inferência
notebooks/desafio_final.ipynb   entrega: narrativa chamando o pacote
models/          model.onnx, classes.json (versionados)
reports/         métricas e figuras geradas
tests/           pytest
```

Cada etapa de treino é executável: `uv run python -m emnist_ocr.<modulo> --help`.

## Convenções

- Python 3.11/3.12, `uv` para ambiente e deps, layout `src/`.
- Código, nomes e docstrings em inglês; notebook, README e docs em português.
- `ruff check` e `ruff format` antes de commitar. `pytest` passando.
- Type hints nas funções públicas. Funções pequenas e puras na inferência (fáceis de testar).
- Sem over-engineering: sem frameworks de config, sem classes onde função resolve.
- Seed fixa (`config.SEED`) em treino e avaliação.
- Notebook sempre executado do início ao fim antes de commitar.

## Fluxo de trabalho

- Seguir as fases do `PLAN.md` em ordem e marcar os checkboxes ao concluir.
- Um commit por passo lógico, mensagem curta em inglês no imperativo.
- Toda mudança passa por PR, mesmo trabalhando sozinho: branch a partir da `main` atualizada
  (`phase-N-<nome>` para fases), push, PR no GitHub, merge só com aprovação. Nunca mergear na
  `main` localmente. O PR é o registro da fase e o momento de revisão humana.
- Não fazer push nem deploy sem pedir.
- Ao descobrir algo novo sobre o ambiente/infra, registrar aqui em "Infra validada" ou
  "Armadilhas conhecidas".
- Ao tomar uma decisão de arquitetura/trade-off ou descobrir algo não óbvio (bug de suposição,
  resultado surpreendente, métrica relevante), adicionar uma entrada em `docs/devlog.md`
  (contexto, decisão, por quê, aprendizado). Ao fim de cada fase, propor as entradas ao usuário.
