# Devlog: decisões e aprendizados

Registro das decisões de arquitetura e do que aprendi no caminho. Matéria-prima para o post
final. O desenvolvimento foi feito com IA (Claude para planejamento, Claude Code para
implementação), como o professor orientou; o foco deste registro é o que eu decidi e validei.

Formato de cada entrada: contexto, decisão, por quê, aprendizado.

---

## 2026-12-05. Planejamento e validação de infra (antes de qualquer ML)

### 1. Validar o deploy antes de treinar qualquer modelo
- **Contexto:** a entrega exige um link público do Hugging Face Spaces que o professor vai testar.
- **Decisão:** antes de escrever código de ML, subir apps descartáveis para provar que o deploy
  funciona.
- **Por quê:** se a hospedagem não funcionar, todo o resto muda (framework, formato do modelo,
  onde roda a inferência). É o risco mais caro de descobrir tarde.
- **Aprendizado:** o risco estava exatamente aí. Ver item 2.

### 2. O plano grátis do Hugging Face mudou: ZeroGPU como saída
- **Contexto:** desde meados de 2026, contas grátis não criam Spaces Gradio/Docker em CPU Basic;
  só Static é livre. A exceção são até 2 Spaces Gradio em ZeroGPU para contas com 30+ dias.
- **Decisão:** usar Gradio em ZeroGPU. Alternativas mapeadas: Static Space com inferência no
  browser (ONNX Runtime Web) ou Gradio na minha VPS com o Space fazendo iframe.
- **Por quê:** atende o enunciado literalmente (Gradio + HF Spaces) sem custo.
- **Aprendizado:** documentação e realidade divergiam (a página de preços ainda dizia CPU Basic
  grátis). Fórum da comunidade foi mais confiável que a doc. Testar na prática > ler.

### 3. ZeroGPU sem usar GPU
- **Contexto:** o modelo é uma CNN pequena; inferência em CPU leva milissegundos. Visitante sem
  login tem ~2 min/dia de GPU e passa por fila.
- **Decisão:** inferência em CPU. Para o ZeroGPU aceitar o app, uma função placeholder decorada
  com `@spaces.GPU` que nunca é chamada.
- **Por quê:** sem consumo de quota, sem fila, resposta instantânea para o professor.
- **Aprendizado:** o ZeroGPU derruba o container se não achar nenhuma função `@spaces.GPU` no
  startup. Descoberto no segundo teste de infra, não na documentação. É uma brecha: anotei o
  plano B caso o HF mude a regra.

### 4. Testes de infra que imprimem números, não só "funcionou"
- **Contexto:** o teste do canvas retornou `contornos=1` ao desenhar um "A". Parecia certo.
- **Decisão:** imprimir métricas brutas (shape, dtype, pixels de tinta) em vez de só sucesso/erro.
- **Aprendizado:** `pixels de tinta=640000` = 800x800, ou seja, a imagem inteira. O canvas vem em
  RGBA com fundo branco **opaco**, e minha suposição (fundo transparente, alpha = traço) estava
  errada. O "1 contorno" era a borda do canvas. Um teste que só dissesse "ok" teria escondido o bug.

### 5. Framework: Keras para treinar, ONNX para servir
- **Contexto:** o enunciado mostra código Keras (vindo de um tutorial), mas não exige framework.
- **Decisão:** treinar em Keras (arquitetura do enunciado literal) e exportar para ONNX; a app
  roda `onnxruntime` em CPU.
- **Por quê:** desacopla o deploy do framework de treino. O Space não instala TensorFlow, a app
  fica leve, e o mesmo `.onnx` serve no plano B (browser).
- **Aprendizado:** separar "onde o modelo é treinado" de "onde ele roda" abre opções. Risco
  mapeado: `tf2onnx` atrasa em relação ao TF, então a Fase 1 é um smoke test de export com modelo
  não treinado (falhar barato, em 10 minutos, e não depois de treinar).

### 6. GitHub como fonte de verdade, HF como destino de deploy
- **Contexto:** o HF Space também é um repo git. Comecei clonando ele, e o push falhou
  (HF não aceita senha; credencial antiga no Keychain).
- **Decisão:** todo o projeto vive no GitHub; o Space recebe só o necessário para a app via
  `hf upload` (depois automatizado com GitHub Action). Descartei o clone do Space.
- **Por quê:** o Space reconstrói o container a cada mudança e exige `app.py` na raiz; notebook,
  treino e testes não pertencem a ele. Dois repos com papéis claros: código vs demo.
- **Aprendizado:** o CLI `hf` (login pelo navegador) resolveu o que o git não resolvia. O HF Hub é
  um hub de artefatos de IA (models, datasets, spaces), não um substituto do GitHub para código.

### 7. Estrutura de projeto: pacote, não notebook
- **Decisão:** layout `src/emnist_ocr/` instalável via `pyproject.toml` + `uv`; notebook como
  narrativa que **chama** o pacote; cada etapa executável com `python -m emnist_ocr.<etapa>`;
  `Makefile` com atalhos.
- **Por quê:** o notebook, os testes e a app usam exatamente a mesma função de pré-processamento.
  Divergência entre o pré-processamento do treino e o da app é a causa clássica de "90% no teste,
  erra tudo no canvas".
- **Fronteira explícita:** módulos de inferência não importam TensorFlow. Dependências separadas
  em extras (`train`, `app`) para o Space instalar só o núcleo leve.

### 8. Como usei IA
- Planejamento (escopo, riscos, arquitetura, ordem das fases) em conversa com o Claude,
  com validação manual de cada passo de infra.
- `CLAUDE.md` com contexto, decisões e armadilhas conhecidas; `PLAN.md` com fases e checkboxes.
  O Claude Code implementa fase a fase; eu reviso, decido e valido.
- Papel humano: definir o que importa testar, desconfiar de resultados "certos demais" (item 4),
  e tomar as decisões de trade-off (itens 2, 3, 5, 6).

---

## 2026-12-06. Fase 1: smoke test do export

### 9. Export nativo do Keras 3 em vez de chamar tf2onnx direto
- **Contexto:** o risco mapeado era o tf2onnx (1.17) não acompanhar TF 2.22 / Keras 3.16 /
  numpy 2.5 / protobuf 7. Plano: testar o export com a CNN do enunciado **sem treinar**.
- **Decisão:** usar `model.export(path, format="onnx")`, que já vem no Keras 3 (por baixo usa o
  tf2onnx no backend TF). Sem fallback e sem código para o caso de falha: funcionou de primeira.
- **Por quê:** uma linha, mantida pelo próprio Keras; a assinatura de entrada sai do modelo, com
  o batch dinâmico.
- **Resultado:** diferença máxima Keras vs `onnxruntime` = **~1e-8** (critério era < 1e-5) num
  lote de 8 imagens aleatórias. Opset 15, só ops padrão (Conv, MaxPool, MatMul, Tanh, Softmax...),
  ~7 MB. A migração para PyTorch não é necessária.
- **Aprendizado:** o Keras recusa exportar um modelo que nunca foi chamado ("The model provided
  has never called"), mesmo já construído com `keras.Input`. `export_onnx` faz uma chamada com
  zeros antes de exportar. O teste de paridade fica no `pytest` e roda de novo a cada mudança
  de versão.
