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

---

## 2026-12-06. Fase 2: dados

### 10. Orientação corrigida no carregamento, conferida no olho
- **Contexto:** o EMNIST grava cada imagem transposta (a própria documentação do
  `tensorflow-datasets` avisa). Treino e teste vêm iguais, então a accuracy não denuncia o
  problema; só a app, que recebe letras de pé, quebraria.
- **Decisão:** `data.fix_orientation` (um `np.transpose`) dentro de `load_split`. Daí em
  diante tudo no projeto trabalha com letras de pé, como as do canvas.
- **Por quê:** corrigir uma vez, na fonte, em vez de lembrar de transpor na app.
- **Verificação:** teste unitário com uma imagem sintética em "L" + grade com 4 amostras de
  cada uma das 47 classes no notebook. Todas de pé e cada rótulo bate com as amostras, o que
  confirma também o mapeamento índice → caractere (`config.CLASSES`).

### 11. O que a grade de amostras já antecipa sobre os erros
- As classes fundidas misturam dois formatos: `F` tem `f`, `J` tem `j`, `M` tem `m`.
- Grupos quase idênticos: `0`/`O`, `1`/`I`/`L` (o `l` é um traço vertical), `2`/`Z`, `5`/`S`,
  `9`/`g`/`q`. Hipótese para a Fase 4: as maiores confusões vão estar aqui, e parte delas é
  ambiguidade do próprio dado, não falha do modelo.

### 12. Dois tropeços de ambiente no download
- `tensorflow-datasets` 4.9.10 importa `importlib_resources` sem declarar a dependência.
  Adicionado ao extra `train`.
- O download do NIST (562 MB) travou em silêncio a 29 MB, sem erro nem timeout. O servidor
  estava ok (~2 MB/s num teste com `curl`); refazer resolveu em ~6 min. Aprendizado: download
  longo precisa de alguém medindo se o arquivo cresce; "rodando" não quer dizer "avançando".
- Números conferidos: 112.800 treino / 18.800 teste, 2.400 e 400 por classe; validação
  estratificada de 10% (240 por classe).

---

## 2026-12-06. Fase 3: baseline

### 13. Treino por script, notebook só carrega os resultados
- **Contexto:** o treino completo leva ~10 min no M2 (CPU) e o notebook é reexecutado do
  início ao fim antes de cada commit.
- **Decisão:** `make train` treina uma vez e grava modelo, histórico, métricas e log em
  `reports/`. O notebook carrega esses arquivos.
- **Por quê:** reexecutar o notebook leva segundos, não 10 minutos a cada fase. O log das
  épocas fica versionado (`reports/baseline_train.log`) como registro do treino.
- **Trade-off:** o notebook não mostra o log do `fit` ao vivo; mostra o comando, a
  configuração e as curvas.

### 14. Resultado do baseline: 86,9% no teste
- Adam 1e-3, batch 128, early stopping na `val_loss` (paciência 3). Parou na época 16,
  melhores pesos na 13. Validação 87,4%, teste **86,88%**, ~10 min.
- Um pouco abaixo dos 87–88% que eu esperava, mas teste e validação concordam.
- **Errei uma previsão no meio do treino:** depois das épocas 4 e 5 piorarem a `val_loss`,
  disse que o treino pararia na 6. Era oscilação; a validação voltou a melhorar até a 13.
  Aprendizado: duas épocas ruins não são tendência, e é para isso que existe a paciência
  do early stopping.
- Overfitting leve e crescente (distância treino/validação de 0,4 para 2,8 pontos). A
  arquitetura do enunciado não tem regularização, o que justifica testar o modelo melhorado
  (Fase 5).

---

## 2026-12-06. Fase 4: avaliação

### 15. Erro concentrado em sósias: 55% dos erros em 14 classes
- Seis grupos (`1/I/L`, `9/q/g`, `F/f`, `0/O`, `2/Z`, `5/S`) concentram 1.356 dos 2.467 erros
  do teste. Confirma a hipótese da entrada 11.
- Consequência: o teto realista no Balanced fica perto de 90%, e o modelo melhorado (Fase 5)
  deve ganhar nos erros fora dos grupos, não dentro deles.

### 16. `F` → `f` é o pior par, e o problema está no rótulo
- 42% dos `F` saem como `f`, mas as imagens são `f` minúsculo (e o inverso também). O rótulo
  do NIST vem do campo do formulário, não do que a pessoa escreveu. O mesmo vale para `q` → `9`.
- Aprendizado: olhar os exemplos de erro antes de culpar o modelo. A taxa sozinha sugeria um
  modelo ruim em `F`.

### 17. A confiança separa dúvida de engano
- Perto de 50% em `1/I/L` (o modelo divide a probabilidade), acima de 80% em `q` → `9` (rótulo
  parece errado) e em `4` → `Y` (erro real do modelo, o caso com mais a ganhar).
- Na app, mostrar o top-3 por letra deixa a dúvida visível para o usuário.

---

## 2026-12-07. Fase 5: modelo melhorado

### 18. Modelo improved: 88,95% com o mesmo esqueleto
- **Decisão:** manter o esqueleto do enunciado (convs 32/48/64 5x5, densas 512/84) e trocar só
  as práticas: ReLU, BatchNorm, Dropout 0,4, augmentation leve (rotação ±11°, deslocamento e
  zoom de 10%, espessamento 2x2 em 30% das imagens) e learning rate caindo pela metade no platô.
- **Por quê:** a comparação mede as práticas, não o tamanho da rede (1,77 M parâmetros nos dois).
- Augmentation e LR schedule são flags desligadas por padrão, para `make train` continuar
  reproduzindo o baseline exatamente.
- Resultado: 86,88% → **88,95%** no teste (389 erros a menos), melhor época 21 de 26, ~24 min
  de CPU (contra 10 min). Sem overfitting: a validação melhorou até o fim.
- **Aprendizado:** o espessamento 3x3 fechava o buraco do `a` quando o traço já era grosso.
  Olhar as amostras aumentadas antes de treinar pegou isso; o número do teste não pegaria.
- O Mac dormiu no meio do treino: o log mostra épocas de horas, mas o `train_seconds`
  (`perf_counter`) não conta o tempo suspenso.

### 19. O ganho veio de fora dos grupos, e o modelo passou a escolher um lado
- Erros fora dos grupos de sósias: 1.111 → 670 (−40%). Dentro: 1.356 → 1.408 (+4%).
  Confirma a previsão da entrada 15.
- O baseline dividia a dúvida; o `improved` chama quase toda elipse de `0` (68% dos `O`) e quase
  todo traço vertical de `1` (~43% dos `I` e dos `L`). No teste do EMNIST é neutro; na app,
  `OLD` viraria `01D`.
- **Decisão:** modo só letras no `predictor` (Fase 6), restringindo o argmax às 37 classes de
  letras. Resolve `0/O`, `1/I/L`, `9/q/g`, `2/Z` e `5/S` de uma vez.
- Ablação sem augmentation ficou de fora: o augmentation mira o canvas, e o teste dele é a app.

---

## 2026-12-07. Fase 6: inferência

### 20. Medir o EMNIST antes de imitar: 22 px, não 20
- **Contexto:** o plano dizia "caber em ~20x20 e centralizar pelo centro de massa", a receita
  do MNIST.
- **Medição no teste (binarizado em 50%):** maior lado da letra com mediana de 22 px, traço de
  2,7 px, e 99% dos pixels de tinta em tons de cinza (o EMNIST foi suavizado antes de reduzir).
  O artigo do EMNIST confirma: a letra é centralizada num quadrado com 2 px de margem.
- **Decisão:** `to_emnist` ajusta o maior lado para 22 px, centraliza a caixa (não o centro de
  massa) e aplica um blur gaussiano leve (σ = 0,6). O blur sozinho vale ~1,5 ponto.
- **Aprendizado:** a receita "conhecida" era de outro dataset. Medir custou um script de 20
  linhas.

### 21. Normalizar a espessura do traço antes de reduzir
- **Contexto:** o pincel do canvas tem espessura fixa, mas a letra pode ser grande ou pequena,
  então a espessura relativa muda muito.
- **Decisão:** estimar a espessura (2 × área / perímetro) e dilatar ou erodir a máscara na
  resolução original para chegar a ~2,7 px na escala final. A erosão tem limite, para não
  partir a letra.
- **Validação:** letras do teste ampliadas 10x e redesenhadas com 4 espessuras de pincel.
  Sem normalização: 84,9% (fino) a 78,6% (muito grosso). Com: 89,3% a 92,5%, contra 93,0% do
  EMNIST direto.
- **Bug pego pela figura:** a simulação dilatava um recorte justo, e o `cv2.dilate` não cresce
  além da borda da imagem; as letras grossas saíam com lados retos e a tabela mostrava 85% no
  "muito grosso". O `to_emnist` já fazia padding antes de dilatar; a simulação não. De novo,
  olhar as imagens pegou o que o número escondia.

### 22. Modo só letras: de 32% para 70% de palavras certas
- Restringir a saída às 37 classes de letras (decisão da entrada 19) sobe a accuracy nas letras
  do teste de 87,9% para 92,8%. Recall de `O`: 28% → 94%; `L`: 50% → 86%.
- Em 400 palavras sintéticas (letras do teste montadas como palavras): segmentação certa em
  98,5%, 93,4% por letra, **69,8% de palavras inteiras**, contra 32,2% com as 47 classes.
- 0,934 elevado ao tamanho médio das palavras (5,2) dá 70%: os erros de letra são
  independentes, e a montagem da palavra não perde nada.

### 23. Testar o pipeline com palavras sintéticas do próprio EMNIST
- **Decisão:** `synth.render_word` monta palavras com letras do teste ampliadas, tamanho,
  altura e espaçamento aleatórios, no formato do Sketchpad (RGBA, fundo branco opaco).
- **Por quê:** testa segmentação, pré-processamento e reconstrução de ponta a ponta com rótulo
  conhecido, sem desenhar à mão. Se a accuracy por letra no pipeline bate com a do modelo no
  EMNIST (93,4% contra 92,8%), a paridade está garantida.
- **Limite:** as palavras sintéticas têm letras do mesmo tamanho e traço contínuo do EMNIST. O
  teste de verdade é o canvas, na Fase 7.
- A fronteira treino/inferência virou teste: um subprocesso importa `predictor` e `synth` e
  falha se `tensorflow` ou `keras` aparecerem em `sys.modules`.

---

## 2026-12-07. Fase 7: app

### 24. A app mostra o que o modelo vê, não só a resposta
- **Decisão:** além da palavra, a app mostra as caixas encontradas, a entrada 28x28 de cada
  letra e o top-3 por letra.
- **Por quê:** quando a palavra sai errada, dá para ver na hora se o problema foi a
  segmentação (caixa errada), o pré-processamento (28x28 estranho) ou o modelo (dúvida entre
  sósias, visível no top-3). Também é o que torna a POC explicável numa demo.
- **Detalhe:** a tabela mostra a classe do EMNIST como ela é. Passar tudo para minúsculas
  juntava `Q` e `q`, que são classes diferentes, e a tabela repetia `q` duas vezes. Só a
  palavra final sai em minúsculas.
- Canvas largo (1200x400) com pincel preto fixo: cabe uma palavra, e o pincel fixo evita cor
  clara que o threshold não pegaria. A espessura não importa tanto, porque o pré-processamento
  normaliza o traço (entrada 21).
- Testado desenhando à mão: funcionou bem.

---

## 2026-12-10. Fase 8: deploy

### 25. O Space recebe uma pasta montada, não o repositório
- **Decisão:** `scripts/build_space.py` monta `build/space/` com uma lista fechada de arquivos
  (app, 5 módulos de inferência, `model.onnx`, `classes.json`, `requirements.txt`, README com
  frontmatter, `.gitattributes`), e `make deploy` sobe essa pasta com `hf upload --delete="*"`.
- **Por quê:** o Space não precisa de TensorFlow nem dos módulos de treino. Com a lista fechada,
  a fronteira treino/inferência vale também no deploy. O teste importa a app a partir da cópia
  montada e falha se o `emnist_ocr` vier do ambiente local ou se o TensorFlow for carregado.
- **Aprendizado:** o primeiro build quebrou porque o Python padrão do Space é 3.10 e o
  `onnxruntime` 1.32 exige 3.11 ou mais. O frontmatter agora fixa `python_version: "3.12"`.
  Antes disso, o Space tinha sumido da conta e foi recriado. Conferir com `hf spaces info`
  antes de assumir que um recurso externo continua lá.
- Teste sem login: pela API (`gradio_client` com `token=False`, a palavra "CASA" voltou como
  `casa`) e desenhando à mão numa aba anônima.

---

## 2026-12-13. Fase 9: entrega

### 26. O notebook é a única peça de código que o professor recebe
- **Contexto:** a entrega é o `.ipynb` e o link do Space. O treino rodava fora do notebook
  (`make train`) e o notebook só carregava os arquivos gravados, então quem abrisse só o
  notebook não via o treino.
- **Decisão:** uma célula `RETRAIN = False` na seção 2.2 (e outra na 4.3). Com `True`, o notebook
  treina, avalia e exporta chamando as mesmas funções dos alvos do `make`.
- **Por quê:** o treino fica visível na entrega sem custar ~35 min a cada reexecução, e não
  existe uma segunda cópia da lógica de treino.
- O notebook também ganhou os links do Space e do GitHub no topo e uma conclusão (seção 6).

### 27. Explicar onde o pipeline se afasta do snippet do enunciado
- **Contexto:** o enunciado sugere blur + Otsu e `cv2.resize(letra, (28, 28))`. O pipeline usa
  threshold fixo, une caixas sobrepostas, filtra ruído e redimensiona mantendo a proporção.
- **Decisão:** a seção 5.4 lista as quatro diferenças e o porquê de cada uma.
- **Por quê:** quem corrige compara com o snippet; sem a explicação, uma escolha deliberada
  parece um desvio. O Otsu, em especial, pode escolher um corte arbitrário num canvas quase
  vazio, e o threshold fixo não, porque o canvas é sempre tinta preta em fundo branco.
- **Aprendizado:** o GIF da app estava no plano mas não era requisito; o enunciado pede só o
  notebook e o link do Space. Ficou um print no README.
