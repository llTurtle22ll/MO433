# Seção 3 — Metodologia e algoritmos implementados (notas de apoio)

> Material de estudo, não texto do relatório. A redação é sua (regras do curso, node6).
> Os fatos abaixo vêm do código e das configs (fonte indicada). As macros `\fact`,
> `\prof`, `\cost` e `\sanity` imprimem o número certo direto no PDF; os valores
> entre parênteses são só para você conferir.

## O que a especificação exige nesta seção

| Item | Onde na especificação |
|---|---|
| Dataset, método, arquiteturas, splits e sementes usados | Seç. 8 |
| Justificar cada decisão do aluno: profundidade, larguras, stem, downsampling, normalização, ativação | Seç. 2.1 |
| Família de tamanhos com **uma** regra de escala; parâmetros, FLOPs e latência de cada um | Seç. 2.1 |
| Adequar o aluno à resolução | Seç. 2.1, 4.3 |
| Parâmetros do professor e do aluno; checkpoint citado; como o professor foi "pooled" | Seç. 2, 3.2, 3.3 |
| Por que VICReg em B (e não o método do professor) | Seç. 2.1 |
| **Caveat**: C vs B difere na fonte da supervisão **e** no objetivo | Seç. 2.1 |
| A com BN em `eval()` e estatísticas padrão: declarar | Seç. 2 |
| Dimensões das features diferem, e a capacidade das sondas também: declarar | Seç. 2 |
| Quais splits foram usados para quê; sobreposição pré-treino/sondas | Seç. 4.2 |
| Viés ImageNet do STL-10 | Seç. 4.2 |
| RBF subamostrado: declarar | Seç. 3.6 |
| Hardware; throughput medido antes de fixar subconjunto e épocas | Seç. 3.9 |
| Mesma grade e mesmo esforço de ajuste em B e C | Seç. 3.6 |

## Organização (já é a do `main.tex`)

3.1 Dados → 3.2 Professor → 3.3 Aluno → 3.4 Linha B → 3.5 Linha C → 3.6 Linha A e
avaliação → 3.7 Orçamento e custo.

Uma figura-esquema das quatro linhas (A–D) e do fluxo treino → features → sondas
ajudaria, mas não existe pronta. Se quiser, faça no TikZ ou em outra ferramenta.

---

## 3.1 Dados e transformações

**STL-10** (`coates2011stl10`)

- Imagens de 96 px nativos.
- Não rotulado: subconjunto fixo de `\fact{stl10}{n_unlabeled}` (20 000) das 100 000
  imagens, escolhido com a semente 0, independente da semente do treino.
- Sondas no split `train` (5 000). Teste no split `test` (8 000), nunca usado em treino,
  destilação ou ajuste das sondas.

**EuroSAT** (`helber2019eurosat`)

- Imagens de 64 px, redimensionadas para 96 px. Não há split oficial.
- Divisão estratificada 80/20 fixa (semente 0): 21 600 treino / 5 400 teste.
- Não rotulado: `\fact{eurosat}{n_unlabeled}` imagens do treino, sem rótulos.
- As imagens das sondas fazem parte do conjunto não rotulado. A Seç. 4.2 pede para dizer
  isso explicitamente.

**Frações rotuladas**

- 1 / 10 / 50 / 100 %, com 3 sorteios estratificados gerados uma vez (código da
  especificação), em `results/<ds>/label_subsets.pkl`.
- Todos os encoders usam os mesmos sorteios.

**Transformação de treino** (B e C idênticas): parâmetros do `VICRegViewTransform` do
lightly.

| Componente | Parâmetros |
|---|---|
| Crop | escala mín. 0,08 |
| Flip | 0,5 |
| Color jitter | p = 0,8 |
| Cinza | 0,2 |
| Blur | 0,5, σ ∈ (0,2; 2,0) |
| Solarização | 0,1 |

- Executada na GPU (kornia, `riba2020kornia`). O motivo está em 3.7.
- B usa duas vistas por imagem. C usa uma vista, e professor e aluno veem **a mesma**
  vista.

**Transformação de avaliação**: resize + center crop + normalize, determinística, igual
para todos os encoders.

**Viés ImageNet** (exigido)

- As imagens do STL-10 vêm do ImageNet, e o DINO e o MAE foram pré-treinados no
  ImageNet-1k sem rótulos. Logo, o professor pode ter visto essas imagens, o que favorece
  C e D.
- O EuroSAT (satélite) entrou como segundo dataset, fora desse domínio.

## 3.2 Professor (linha D)

- **Checkpoint:** `\fact{stl10}{teacher}` (`vit_small_patch16_224.dino`, via timm:
  `wightman2019timm`), citando também `caron2021dino` e `dosovitskiy2021vit`.
- **Tamanho:** `\prof{stl10}{D}{params}` M parâmetros (21,7), `\prof{stl10}{D}{gflops}`
  GFLOPs (9,20). Feature: token CLS com `\prof{stl10}{D}{dim}` dimensões (384).
- **Entrada:** 224 px, redimensionada de 96 por interpolação bicúbica, com a normalização
  do ImageNet. Roda em fp16 sob `no_grad`, sempre em `eval()`.
- **Pré-treino:** ImageNet-1k train (1,28 M imagens, rótulos não usados), 800 épocas.
- **Custo de pré-treino:** `\fact{stl10}{teacher_pretrain_gpuh}` GPU-h (3 098). É uma
  **estimativa**, dentro do intervalo 2 662–3 098.
  - 3 098 = 800 ép. × 0,242 h/ép. (Tab. 8 do DINO) × 16 GPUs.
  - 2 662 vem do README oficial (2,6 dias, 300 ép., 16 GPUs), extrapolado.
  - Fontes no comentário de `configs/stl10.yaml`.
- **Sanity check** (exigido na Seç. 3.3 antes de seguir):

  | Dataset | k-NN 100 % | k-NN 1 % | NMI |
  |---|---|---|---|
  | STL-10 | `\sanity{stl10}{D}{knn100}` | `\sanity{stl10}{D}{knn1}` | `\sanity{stl10}{D}{nmi}` (0,90) |
  | EuroSAT | `\sanity{eurosat}{D}{knn100}` | | `\sanity{eurosat}{D}{nmi}` (0,76) |

- **Professor extra (MAE):** `\fact{stl10}{mae_teacher}`, com
  `\prof{stl10}{D-mae}{params}` M (85,8) e `\prof{stl10}{D-mae}{dim}`-d (768).
  - Feature: **média dos patch tokens** após o LayerNorm final (o MAE não treina o CLS).
  - Custo estimado em `\fact{stl10}{mae_pretrain_gpuh}` GPU-h (2 511): o tempo do ViT-L
    escalado pela razão de FLOPs B/L = 0,467.
  - Pode ficar só na subseção de extras.

## 3.3 Projeto do aluno (é avaliado pela justificativa)

Fonte: docstring de `src/mo433/models.py`. Cada decisão abaixo e a razão registrada no
código. Escreva a justificativa com suas palavras e verifique se concorda com cada uma.

| Decisão | Escolha | Razão registrada |
|---|---|---|
| Stem | conv 3×3/s2 + 3×3/s1 (96 → 48 px) | stem do ResNet (7×7/s2 + max-pool, ÷4) jogaria fora resolução cedo demais em 96 px; stem CIFAR (3×3/s1, sem downsampling) quadruplicaria os FLOPs de todos os estágios. Seç. 4.3 da especificação |
| Corpo | 4 estágios × 2 blocos básicos residuais (duas conv 3×3) | resoluções 48, 24, 12, 6; o primeiro bloco dos estágios 2–4 tem stride 2; atalho 1×1 quando a forma muda |
| Tipo de conv | 3×3 comum, não depthwise-separable | mais rápida por FLOP na GPU e se comporta bem com BN em SSL |
| Larguras | (w, 2w, 4w, 8w) | dobra a cada redução de resolução (padrão ResNet) |
| Normalização / ativação | BatchNorm + ReLU | padrão no VICReg; as estatísticas da BN são o que a linha A mantém em `eval()` |
| Saída | GAP → vetor de 8w dimensões, sem cabeça | exigido pela Seç. 3.2 |
| Inicialização | Kaiming normal; último BN de cada bloco zerado | cada bloco começa como identidade e estabiliza o início do treino. Para citar a técnica: Goyal et al. 2017, "Accurate, Large Minibatch SGD", **não está no .bib** |
| Regra de escala | só a largura w | profundidade, stem e resolução são iguais; parâmetros crescem com ~w² |

**Números da família** (`tables/stl10_profile`, tab:profile)

| Variante | w | Params (M) | Dim | GFLOPs |
|---|---|---|---|---|
| XS (extra) | `\fact{stl10}{width_XS}` (16) | `\prof{stl10}{XS}{params}` (0,70) | 128 | `\prof{stl10}{XS}{gflops}` (0,17) |
| S | `\fact{stl10}{width_S}` (24) | `\prof{stl10}{S}{params}` (1,58) | `\prof{stl10}{S}{dim}` (192) | `\prof{stl10}{S}{gflops}` (0,38) |
| M (extra) | `\fact{stl10}{width_M}` (32) | `\prof{stl10}{M}{params}` (2,80) | 256 | `\prof{stl10}{M}{gflops}` (0,67) |
| L | `\fact{stl10}{width_L}` (48) | `\prof{stl10}{L}{params}` (6,31) | `\prof{stl10}{L}{dim}` (384) | `\prof{stl10}{L}{gflops}` (1,50) |
| Referência: resnet18 | — | `\prof{stl10}{resnet18}{params}` (11,18) | 512 | 0,67 |

- O professor tem 3,4× os parâmetros e 6,1× os FLOPs/imagem do L (9,20 contra 1,50
  GFLOPs). A especificação pede que o professor seja "clearly larger" que a maior
  variante.
- A faixa da especificação para o aluno é ≈ 0,5–10 M (Seç. 3.9); todas as variantes estão
  dentro.
- **Caveat de dimensão** (exigido): as features têm 192 (S), 384 (L), 384 (D) e 768
  (D-mae) dimensões, então a capacidade das sondas difere. Note que L e D têm a mesma
  dimensão.

**Latência** (`src/mo433/profile_models.py`)

- GPU em fp32 e `eval()`, lote 1 e lote `\fact{stl10}{latency_batch}`, 10 iterações de
  aquecimento e média de 50.
- CPU com 1 e 16 threads.
- Dispositivo: `\fact{stl10}{device}` / `\fact{stl10}{cpu_device}`.

## 3.4 Linha B — treino direto (VICReg)

- **Implementação:** lightly (`susmelj2020lightly`), expander de 3 camadas × 2048,
  λ = 25, μ = 25, ν = 1. As duas vistas passam juntas pelo backbone. O projetor é
  descartado.
- **Por que VICReg** (exigido dizer): é o padrão sugerido pela especificação (Seç. 1 e
  2.1): sem negativos, sem EMA, robusto a batches pequenos e menos propenso a colapso.
- **Por que não DINO na convnet** (o "mais limpo"): a especificação diz que ele é mais
  caro, propenso a colapso abaixo de ~96 px e exige ajuste de centering/sharpening e
  multi-crop. Diga qual foi a sua escolha e por quê (Seç. 2.1 pede isso).
- **Checagem de colapso** (exigida na Seç. 3.4; a curva de perda não basta):
  - std das features normalizadas, por época;
  - sanity nas features finais: k-NN a 100 % > 2× acaso, std × √d > 0,1, NMI > 0,1.
  - **Todos os B passaram**, inclusive os extras (`results/<ds>/sanity/*.json`), por
    exemplo `\sanity{stl10}{B-S-s0}{passed}`.
- **Caveat obrigatório:** C vs B muda duas coisas ao mesmo tempo, a fonte da supervisão
  (professor congelado × objetivo próprio) e o objetivo (cosseno × VICReg). Por isso o gap
  não pode ser atribuído só à destilação. A especificação sugere moderar a conclusão ou
  discutir como um B mais forte ou mais fraco moveria o gap.

## 3.5 Linha C — destilação

- **Projetor:** Linear → BN1d → GELU → Linear(384) sobre o vetor do aluno.
  - Oculto de 2048, o padrão da especificação (`proj_hidden: 2048` em
    `configs/stl10.yaml`).
- **Perda:** 1 − cosseno com o token CLS do professor, que é exatamente o código da
  Seç. 3.5 da especificação.
- **Vista:** professor e aluno recebem a **mesma** vista aumentada; o professor a recebe
  redimensionada para 224 px. O projetor é descartado.
- **Sem rótulos, logits ou cabeça de classificação.**
- **Custo do professor:** o forward é cronometrado à parte (CUDA events):
  `\cost{stl10}{C-S}{teacherh}` (0,27) de `\cost{stl10}{C-S}{gpuh}` (0,37) GPU-h por treino
  de C-S. O professor responde por ~73 % do custo de C-S.
- **Cache do professor** (Seç. 3.9, opcional): **não** foi usado. A augmentação é contínua,
  com vistas novas a cada época, então o professor roda em todo passo. Vale dizer isso,
  porque explica por que C custa mais que B.

## 3.6 Linha A e protocolo de avaliação

- **A:** aluno com inicialização aleatória, BN em `eval()` com as estatísticas padrão
  (declare isso). Mesmas sementes de B/C.
- **Extração de features:** encoders congelados, features extraídas uma vez e guardadas em
  `features/<ds>/*.npz`.
- **Pré-processamento:** L2 → `StandardScaler` ajustado só no subconjunto de treino da
  sonda (`pedregosa2011sklearn`).
- **Sondas:**
  - k-NN cosseno, k = min(20, n por classe), regra fixa e não ajustada;
  - SVM linear (`LinearSVC`);
  - SVM RBF.
- **Hiperparâmetros:** escolhidos uma vez, por CV de `\fact{stl10}{probe_cv_folds}` folds
  em `\fact{stl10}{probe_tuned_on}` (B-S-s0) a 100 %, e congelados para todos os encoders.

  | Dataset | C linear | C RBF | γ |
  |---|---|---|---|
  | STL-10 | `\fact{stl10}{linear_C}` (0,01) | `\fact{stl10}{rbf_C}` (10) | `\fact{stl10}{rbf_gamma}` (0,008) |
  | EuroSAT | `\fact{eurosat}{linear_C}` (0,1) | `\fact{eurosat}{rbf_C}` (10) | `\fact{eurosat}{rbf_gamma}` (0,008) |

- **RBF subamostrado** a `\fact{stl10}{rbf_max_train}` exemplos. Só afeta o EuroSAT a
  50/100 %, porque o treino do STL-10 tem 5 000 imagens.
- **Sementes:** S `\fact{stl10}{seeds_S}`, L `\fact{stl10}{seeds_L}`, cada uma com 3
  sorteios por fração.
  - A dispersão é calculada sobre sementes × sorteios: n = 9 para S e n = 6 para L; para D
    só os sorteios variam (n = 3).
- **Critério:** um gap é "conclusivo" somente se |gap| > √(σ_a² + σ_b²). Essa regra é sua
  formalização do "differences smaller than the seed-to-seed spread are inconclusive"
  (Seç. 2). Explique a escolha.
- **Diagnósticos:**
  - k-means com k = nº de classes, avaliado por NMI e ARI;
  - std × √d das features L2-normalizadas;
  - posto efetivo (`roy2007effrank`);
  - t-SNE (`vandermaaten2008tsne`) de 2 000 pontos do teste, perplexidade 30, com os
    mesmos parâmetros para todos;
  - extras: CKA linear (`kornblith2019cka`) e recall por classe.

## 3.7 Orçamento e custo medido

**Hardware:** `\fact{stl10}{device}` (RTX 5070 Ti Laptop, 12 GB) e
`\fact{stl10}{cpu_device}`.

**Throughput medido antes de fixar o orçamento** (Seç. 3.9; `results/<ds>/throughput.json`,
lote 256, AMP)

| Medição | img/s |
|---|---|
| Carregador com augmentação na CPU (lightly) | `\fact{stl10}{thr_loader_lightly}` (≈ 3 540) |
| Carregador com augmentação na GPU (kornia) | `\fact{stl10}{thr_loader_gpu}` (≈ 12 270) |
| Forward do professor a 224 px | `\fact{stl10}{thr_teacher_fwd}` (≈ 1 850) |
| Passo B-S / C-S | `\fact{stl10}{thr_step_B_S}` (≈ 3 280) / `\fact{stl10}{thr_step_C_S}` (≈ 1 570) |
| Passo B-L / C-L | `\fact{stl10}{thr_step_B_L}` (≈ 1 620) / `\fact{stl10}{thr_step_C_L}` (≈ 1 260) |

- O carregador na CPU ficaria perto do passo de B-S. Com a augmentação na GPU, o gargalo de
  C passa a ser o professor.
- A estimativa total era de 4,7 h para os 20 treinos, por isso 20 000 imagens e 100 épocas
  foram mantidos.

**Orçamento (B = C)**

- `\fact{stl10}{epochs}` épocas (100) e lote `\fact{stl10}{batch_size}` (256), o que dá
  7 800 passos com 100 % dos dados.
- AdamW (`loshchilov2019adamw`) com lr `\fact{stl10}{lr}` e wd
  `\fact{stl10}{weight_decay}`, sem wd em BN/bias.
- Warmup de `\fact{stl10}{warmup_epochs}` épocas, depois cosseno até
  `\fact{stl10}{min_lr_ratio}` do lr.
- AMP fp16 e `channels_last`.
- Por passo, B faz forward de 2 vistas e C de 1 (mesmo lote, mesmos passos).

**Varredura de lr** (`results/stl10/sweep/sweep_train.lr.csv`)

- Mesma grade para B e C, 20 épocas, aluno S, semente 0, avaliada por k-NN com CV de 5
  folds no split train.

  | lr | B | C | Média |
  |---|---|---|---|
  | 5e-4 | 0,433 | 0,609 | 0,521 |
  | 1e-3 | 0,465 | 0,679 | 0,572 |
  | 2e-3 | 0,509 | 0,733 | 0,621 |
  | **4e-3** | **0,529** | 0,751 | **0,640** |
  | 8e-3 | 0,439 | **0,776** | 0,608 |

- 4e-3 foi escolhido por ter a melhor média e ser o ótimo de B. O melhor de C seria 8e-3,
  ou seja, a escolha **não favorece C**: é um argumento de justiça (Seç. 3.4, "resist
  it").
- O EuroSAT usou o mesmo lr, sem nova varredura. Declare isso.

**GPU-h medidas**

| Dataset | Principal | Ablação | Extras |
|---|---|---|---|
| STL-10 | `\cost{stl10}{total}{main}` (3,49) | `\cost{stl10}{total}{ablation}` (1,72) | `\cost{stl10}{total}{extras}` (11,75) |
| EuroSAT | `\cost{eurosat}{total}{main}` | `\cost{eurosat}{total}{ablation}` | `\cost{eurosat}{total}{extras}` |

## Depois de escrever

Mande cada subseção. Eu confiro se cada fato bate com o código e as configs, se todos os
itens "exigidos" acima aparecem e reviso a clareza.
