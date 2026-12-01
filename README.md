# MO433 — Destilando representações não supervisionadas em modelos pequenos

Projeto da disciplina MO433 (UNICAMP, 2S2026), seguindo `mo433_project_specification.pdf`.
O código mede se **destilar um ViT auto-supervisionado congelado (DINO ViT-S/16) em uma
convnet pequena (linha C)** é melhor do que **treinar a mesma convnet diretamente com
VICReg (linha B)**, com orçamento igual. Há duas linhas de referência: **A** (aluno com
inicialização aleatória) e **D** (o próprio professor).

| # | Encoder | Papel | Onde |
|---|---|---|---|
| A | aluno, init aleatória (BN em `eval()`, estatísticas padrão) | baseline | `models.load_encoder` |
| B | aluno treinado do zero com VICReg (lightly) | comparação | `train.py --row B` |
| C | mesmo aluno destilado do professor congelado (cosseno) | pipeline proposto | `train.py --row C` |
| D | DINO ViT-S/16 congelado (`timm: vit_small_patch16_224.dino`, token CLS) | teto / custo | `models.Teacher` |

## Escolhas do experimento (padrões da especificação)

* **Dataset principal: STL-10** (96 px). Não rotulado: subconjunto aleatório fixo de
  20 000 das 100 000 imagens (`dataset.subset_seed=0`). Sondas: split `train` (5 000
  rotuladas) nas frações 1/10/50/100 %, com 3 sorteios estratificados por fração. Teste:
  split `test` oficial (8 000), nunca usado em treino, ajuste de hiperparâmetros ou sondas.
  **Viés:** as imagens do STL-10 vêm do ImageNet, que o professor viu no pré-treino
  (favorece C e D). `configs/eurosat.yaml` traz um segundo experimento fora do ImageNet.
* **Professor:** DINO ViT-S/16 (21,7 M parâmetros, 384-d), em 224 px, fp16 sob `no_grad`.
* **Linha B:** VICReg (padrão recomendado para GPU modesta), loss e transform do `lightly`.
* **Ablação (Seção 5):** quantidade de dados não rotulados, 50 % vs 100 % (aninhados),
  nos dois tamanhos de aluno, linhas B e C, mesmas sementes.
* **Sementes:** 3 para o aluno S (0, 1, 2), 2 para o aluno L (0, 1). Vale para A, B e C.

### Design do aluno (Seção 2.1)

Convnet residual própria (`src/mo433/models.py`), com o mesmo design para todas as variantes:

| Decisão | Escolha | Justificativa |
|---|---|---|
| Stem | 3×3/s2 → 3×3/s1 (96 → 48 px) | o stem do ResNet ImageNet (7×7/s2 + max-pool, /4) descarta resolução cedo demais para 96 px; o stem CIFAR (s1) quadruplica os FLOPs |
| Corpo | 4 estágios × 2 blocos básicos residuais (dois 3×3) | profundidade suficiente para campo receptivo global em 6×6; conv 3×3 densa é mais rápida por FLOP em GPU que depthwise |
| Larguras | (w, 2w, 4w, 8w) a 48, 24, 12, 6 px | dobra canais ao reduzir resolução (custo por estágio ~constante) |
| Downsampling | stride 2 no 1º bloco dos estágios 2–4, atalho 1×1 | padrão estável |
| Normalização / ativação | BatchNorm / ReLU | padrão do VICReg; BN é o que a linha A mantém em `eval()` |
| Saída | global average pooling → vetor 8w, sem cabeça de classificação | interface exigida (Seção 3.2) |
| Init | Kaiming; último BN de cada bloco zerado | cada bloco começa como identidade (treino estável) |
| **Família** | **uma regra: multiplicador de largura w** | S (w=24): 1,58 M params, 192-d, 0,38 GFLOPs; L (w=48): 6,31 M params, 384-d, 1,50 GFLOPs |

O professor (21,7 M) é ~3,4× maior que a maior variante. `resnet18` do timm (11,2 M)
aparece em `model_profile.csv` só como ponto de referência.

## Instalação

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate   # ou python -m venv
uv pip install -e .            # ou: pip install -r requirements.txt && pip install -e .
```

No **Colab/Kaggle** (GPU T4/P100, recomendado; a especificação pressupõe 8–12 GB):

```bash
!git clone https://github.com/llTurtle22ll/MO433.git MO433 && cd MO433 && pip install -q -e .
!bash run_all.sh configs/stl10.yaml
```

As execuções são idempotentes: treinos terminados são pulados e treinos interrompidos
continuam do último checkpoint (`train.ckpt_every`), o que permite reiniciar a sessão.
Para persistir entre sessões, aponte `paths.*` e `dataset.root` para o Google Drive com
`--set`, p.ex. `--set paths.runs=/content/drive/MyDrive/mo433/runs`.

**Download do STL-10:** o `torchvision` baixa de `http://ai.stanford.edu/~acoates/stl10/`,
que em 2026-11 recusa conexões. O mesmo arquivo está em `cs.stanford.edu` (md5 conferido):

```bash
mkdir -p data && cd data
curl -L -O https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
echo "91f7769df0f17e558f3565bffb0c7dfb  stl10_binary.tar.gz" | md5sum -c && tar xzf stl10_binary.tar.gz
```

O download do `torchvision` é pulado quando os arquivos de `data/stl10_binary/` já existem.

## Reprodução

Todas as tabelas e figuras são regeneradas do zero, nesta ordem, para cada dataset
(`configs/stl10.yaml` e `configs/eurosat.yaml`):

```bash
bash run_all.sh configs/stl10.yaml       # 1. comparação principal + ablação (~5,2 GPU-h)
bash run_extras.sh configs/stl10.yaml    # 2. experimentos extras (~11,8 GPU-h)
python -m mo433.latex_tables  --config configs/stl10.yaml   # 3. tabelas LaTeX do relatório
python -m mo433.latex_numbers --config configs/stl10.yaml   # 4. macros de números do relatório
bash report/make_overleaf.sh             # 5. (opcional) zip para o Overleaf
```

O mesmo vale para `configs/eurosat.yaml` (5,2 + 11,8 GPU-h). O teste rápido na CPU, com
dados sintéticos, exercita o pipeline inteiro em poucos minutos (os números não
significam nada):

```bash
bash run_all.sh configs/smoke.yaml && bash run_extras.sh configs/smoke.yaml
```

A varredura de taxa de aprendizado **não** faz parte do `run_all.sh`: o valor escolhido
(4e-3) já está em `configs/stl10.yaml`. Para refazê-la (~0,6 GPU-h):

```bash
python -m mo433.sweep --config configs/stl10.yaml --param train.lr --values 5e-4 1e-3 2e-3 4e-3 8e-3 --epochs 20
```

`SKIP_THROUGHPUT=1 bash run_all.sh ...` pula a medição de throughput (só informativa).
Os scripts são idempotentes: treinos, features e sondas já existentes são reaproveitados,
então, para refazer uma etapa, apague a saída dela (ou use `--overwrite`, onde existir).

Etapa por etapa (o `run_all.sh` só encadeia estes comandos):

| Etapa | Comando (`--config configs/stl10.yaml` em todos) | Saída |
|---|---|---|
| Cache dos dados + subconjuntos rotulados (gerados **uma vez**) | `python -m mo433.make_subsets` | `data/cache/*.npz`, `results/stl10/label_subsets.pkl` |
| Sanity check do professor (k-NN, std do embedding, NMI) | `python -m mo433.sanity --encoder D` | `results/stl10/sanity/D.json` |
| Throughput (loader, passo de B, forward do professor, passo de C) | `python -m mo433.throughput` | `results/stl10/throughput.json` |
| Varredura curta de hiperparâmetros, mesma grade para B e C (CV no split de treino; fora do `run_all.sh`) | `python -m mo433.sweep --param train.lr --values 5e-4 1e-3 2e-3 4e-3 8e-3 --epochs 20` | `results/stl10/sweep/` |
| Treino linha B / C | `python -m mo433.train --row B --size S --seed 0` | `runs/stl10/B-S-s0/{backbone.pt,log.csv,summary.json}` |
| Treino da ablação | `... --set train.data_frac=0.5` | `runs/stl10/B-S-s0-data50/` |
| Lista de todos os treinos | `python -m mo433.registry` | stdout |
| Extração de features (transform determinístico) | `python -m mo433.extract --all` | `features/stl10/<encoder>.npz` |
| Checagem de colapso de B | `python -m mo433.sanity --encoder B-S-s0 ...` | `results/stl10/sanity/` |
| C e γ do SVM por CV, **uma vez**, em B-S-s0 a 100 % | `python -m mo433.probes tune` | `results/stl10/probe_hparams.json` |
| Sondas k-NN / SVM linear / SVM RBF | `python -m mo433.probes evaluate` | `results/stl10/probes_raw.csv` |
| k-means NMI/ARI, std e posto efetivo | `python -m mo433.probes diagnose` | `results/stl10/diagnostics.csv` |
| Projeção 2-D (t-SNE; `--method umap` opcional) | `python -m mo433.probes project` | `results/stl10/tsne/` |
| Parâmetros, FLOPs, latência | `python -m mo433.profile_models` | `results/stl10/model_profile.csv` |
| Tabelas (média ± desvio, gap C−B, custo, ablação) | `python -m mo433.analyze` | `results/stl10/tables.md` + CSVs |
| Figuras | `python -m mo433.plots` | `results/stl10/figures/*.png` |

Qualquer entrada da config pode ser sobrescrita com `--set chave=valor`
(ex.: `--set train.epochs=50 dataset.n_unlabeled=10000`).

### De onde vem cada tabela e figura

Todos os caminhos são relativos a `results/<ds>/` (`<ds>` = `stl10` ou `eurosat`). Os
arquivos abaixo estão versionados no git; os checkpoints (`runs/`) e as features
(`features/`) não, por tamanho, e são recriados pelos scripts.

| Saída | O que é | Gerada por |
|---|---|---|
| `tables.md` | tabela principal (encoder × fração × sonda, média ± desvio), execuções individuais, gap C−B, retenção C/D, grade da ablação, custo por treino, ganho por GPU-h, diagnósticos | `mo433.analyze` |
| `table_summary.csv`, `gap_*_minus_*.csv`, `training_costs.csv`, `worth_it.csv`, `table_diagnostics.csv` | os mesmos dados em CSV | `mo433.analyze` |
| `probes_raw.csv`, `probes/*.csv` | acurácia de cada sonda por encoder, semente, fração e sorteio | `mo433.probes evaluate` |
| `diagnostics.csv` | k-means NMI/ARI, std × √d e posto efetivo por encoder | `mo433.probes diagnose` |
| `label_subsets.pkl` | os 3 sorteios estratificados de cada fração | `mo433.make_subsets` |
| `probe_hparams.json` | C/γ das SVMs, escolhidos por CV em B-S-s0 a 100 % | `mo433.probes tune` |
| `sanity/*.json` | sanity check do professor e checagem de colapso de B | `mo433.sanity` |
| `model_profile.csv` | parâmetros, FLOPs e latência na GPU | `mo433.profile_models` |
| `throughput.json` | throughput do loader, do passo de treino e do professor | `mo433.throughput` |
| `sweep/sweep_train.lr.csv` | varredura de lr (só STL-10) | `mo433.sweep` |
| `figures/label_efficiency_{linear_svm,knn,rbf_svm}.png` | curva label-efficiency (figura principal) | `mo433.plots` |
| `figures/projection_tsne_{S,L}.png`, `tsne/*.npz` | painel de 4 projeções t-SNE | `mo433.probes project` + `mo433.plots` |
| `figures/gap_vs_params.png` | gap C−B (± dispersão) vs parâmetros do aluno | `mo433.plots` |
| `figures/ablation_grid.png` | grade da ablação (dados × tamanho) | `mo433.plots` |
| `figures/training_curves.png` | perda e std das features por época | `mo433.plots` |
| `extras/tables_extras.md`, `extras/*.csv`, `extras/figures/*.png` | extras: tamanhos, épocas, patch tokens, professor MAE | `mo433.extras evaluate` + `mo433.extras report` |
| `extras/model_profile_extras.csv` | perfil dos tamanhos e professores extras (GPU) | `mo433.profile_models --extras` |
| `report/tables_report.md`, `report/*.csv`, `report/figures/*.png` | CKA, acurácia por classe, matrizes de confusão, tabela de latência na CPU | `mo433.compare` |
| `report/model_profile_cpu_t{1,16}.csv` | latência na CPU com 1 e 16 threads | `mo433.profile_models --device cpu` |
| `report/tables/<ds>_*.tex` (raiz do repo) | tabelas LaTeX do relatório | `mo433.latex_tables` |
| `report/numbers/<ds>.tex`, `macros.tex` (raiz do repo) | números do relatório como macros LaTeX | `mo433.latex_numbers` |
| `run_all.log`, `run_extras.log`, `sweep_lr.log` | logs das execuções usadas | saída dos scripts |

### Verificação de reprodutibilidade (2026-11-30)

Feita na mesma máquina e no mesmo ambiente dos resultados versionados (RTX 5070 Ti
Laptop, torch 2.15.0+cu132, venv do projeto), com tudo gravado num diretório separado
(`--set paths.results=... paths.features=... paths.runs=...`) e comparado depois com o
que está no git.

1. **Treino.** B-S-s0 e C-S-s0 foram treinados de novo do zero. Os pesos ficaram idênticos
   bit a bit (os 126 tensores) e a perda final também. Só as GPU-horas medidas mudaram.
2. **Features.** A-S-s0, B-S-s0, C-S-s0, C-L-s1 e D foram extraídos de novo, e as features
   ficaram idênticas bit a bit (diferença máxima 0). A partir delas, `sanity`,
   `probes tune` (mesmos C/γ), `probes evaluate` e `probes diagnose` deram os mesmos
   números.
3. **Pós-processamento, nos dois datasets.** A partir das features em cache, foi refeito
   tudo o que vem depois:
   - `make_subsets` e `sanity`;
   - `probes tune/evaluate/diagnose/project`, `analyze` e `plots`;
   - `extras evaluate/report` (sizes, epochs, patch, mae) e `compare`;
   - `latex_tables` e `latex_numbers`.

   O resultado foi comparado com os 381 arquivos versionados (`results/<ds>/**`,
   `report/tables/*.tex` e `report/numbers/*.tex`, sem os de tempo).
   - **352 ficaram idênticos.** Entre eles estão os subconjuntos rotulados, os
     hiperparâmetros das sondas, os t-SNE e quase todas as figuras e tabelas.
   - **29 têm diferenças mínimas**, todas vindas de 5 células:
     - 4 células do SVM linear com 1 % dos rótulos, em cada uma **uma** imagem de teste
       mudou de classe: STL-10 B-S-s1-data50, C-S-s0 e C-S-s1-ep50 (±1/8000), e EuroSAT
       A-M-s2 (±1/5400).
     - O k-means do EuroSAT C-S-s1-ep50 (ΔNMI = 2,4·10⁻⁴).

   Nas médias, a diferença é de no máximo 5·10⁻⁵, e nas figuras menos de 0,15 % dos pixels
   mudou. Nenhum gap passou de conclusivo para inconclusivo ou ao contrário. A única macro
   do relatório afetada foi a do SVM linear de A-M a 1 % no EuroSAT, que passou de 0,452
   para 0,451.
4. **Perfil dos modelos.** Parâmetros, FLOPs e dimensão das features ficaram idênticos. As
   latências variaram até ~80 % (a de batch 1 na GPU é a mais instável), como as
   GPU-horas e o throughput.

**Origem das diferenças.**
- O `LinearSVC` (`src/mo433/probes.py`, `linear_svc`) não fixa `random_state`.
- Com 1 % dos rótulos há menos exemplos do que dimensões, então o `dual="auto"` escolhe o
  solver dual do liblinear, que embaralha as amostras com uma semente sorteada a cada
  execução. Repetir o mesmo ajuste 6 vezes deu 0,682 e 0,682125. Com `random_state=0`, o
  resultado é sempre o mesmo.
- Nas frações maiores, o solver é o primal, que é determinístico.
- A diferença do k-means (`random_state=0`) vem da ordem das somas em ponto flutuante
  entre threads.

**O que esperar ao reproduzir.**
- No mesmo hardware e com as mesmas versões, os números batem até a 3ª/4ª casa decimal,
  com as exceções acima.
- Em outra GPU ou com outras versões de torch/cuDNN/scikit-learn, o treino não é idêntico
  bit a bit (o cuDNN escolhe kernels diferentes). Os resultados devem cair dentro da
  dispersão entre sementes que as tabelas reportam, e as conclusões, que só usam gaps
  maiores que essa dispersão, devem se manter.
- Medidas de tempo (GPU-h, latência, throughput) dependem da máquina e da carga.

## Experimentos extras (Seção 9 da especificação) e material do relatório

Depois do `run_all.sh`, para cada dataset:

```bash
bash run_extras.sh configs/stl10.yaml        # ~12 GPU-h por dataset nesta máquina
EXTRAS="sizes epochs" bash run_extras.sh configs/eurosat.yaml   # só alguns
python -m mo433.latex_tables --config configs/stl10.yaml        # report/tables/stl10_*.tex
python -m mo433.latex_numbers --config configs/stl10.yaml       # report/numbers/stl10.tex
```

`mo433.latex_numbers` transforma cada número dos resultados numa macro LaTeX (`\acc`, `\gap`,
`\gapc`, `\diag`, `\cost`, `\prof`, `\fact`, ...), para o texto do relatório citar valores
sem copiá-los à mão; a lista de chaves fica no fim de cada `report/numbers/<ds>.tex`.

Cada extra muda **uma** coisa em relação à comparação principal e reaproveita os treinos
principais como referência: mesmas sementes, subconjuntos rotulados, pré-processamento e
C/γ congelados. A mudança fica no nome do treino (`utils.run_tag`). Nada disso altera as
tabelas principais. Definições em `extras:` de `configs/stl10.yaml`.

| Extra | O que muda | Treinos | Saída |
|---|---|---|---|
| `sizes` | alunos XS (w=16, 0,70 M) e M (w=32, 2,80 M), mesma regra de escala | B e C, 3 sementes cada (+ A) | acurácia e gap C−B vs parâmetros com 4 tamanhos |
| `epochs` | 25 e 50 épocas (warmup 10 %, como na varredura), aluno S | B e C, 3 sementes | acurácia vs épocas e vs GPU-horas |
| `patch` | C destila também os patch tokens: projetor 1×1 no mapa final do aluno (6×6) contra a grade 14×14 do professor reduzida por média de área a 6×6; perda cos(CLS) + cos médio por posição | C, S (3) e L (2) | `C-*-patch` vs C e B |
| `mae` | 2º professor, da outra família: MAE ViT-B/16 (`vit_base_patch16_224.mae`, 86 M, média dos patch tokens após o LayerNorm final) | C, S (3) e L (2), + `D-mae` (com sanity check) | `C-*-mae` vs B, vs C (DINO) e vs `D-mae` |

Saídas: `results/<ds>/extras/tables_extras.md`, CSVs e `figures/`;
`results/<ds>/report/` (`mo433.compare`): CKA linear com o(s) professor(es) e matriz
de CKA, acurácia por classe e matrizes de confusão (SVM linear a 100 %), latência na CPU
com 1 e 16 threads.

Custo de pré-treino do MAE (estimativa, ver comentário na config): o artigo e o repositório
só cronometram o ViT-L (42 h em 64 V100 para 800 épocas; 31 h em 128 núcleos TPU-v3 para
1 600). O checkpoint liberado é o "usado no artigo", pré-treinado por 1 600 épocas. A
razão de FLOPs de um passo de pré-treino MAE B/L é 0,467 (medida com `FlopCounterMode`),
então: 42 × 64 × 2 × 0,467 ≈ **2 511 GPU-horas V100** (pela rota TPU, 1 853 horas de núcleo
TPU-v3).

Gaps em que nenhum dos dois lados tem dispersão (os dois professores a 100 %, um único
resultado determinístico cada) ficam com `conclusive` vazio: não há com o que comparar.

**Execução (2026-11-10/11):** 34 treinos por dataset, 11,75 GPU-h medidas no STL-10 e
11,78 no EuroSAT; todos os B passaram no checador de colapso (`sanity`), assim como o
`D-mae`. SVM linear a 100 % dos rótulos (média sobre sementes; tabelas completas em
`results/<ds>/extras/tables_extras.md`):

| Encoder | STL-10 B | STL-10 C | EuroSAT B | EuroSAT C |
|---|---|---|---|---|
| XS (0,70 M) | 0,701 | 0,857 | 0,939 | 0,966 |
| S (1,58 M) | 0,727 | 0,886 | 0,949 | 0,972 |
| M (2,80 M) | 0,740 | 0,905 | 0,955 | 0,972 |
| L (6,31 M) | 0,761 | 0,921 | 0,954 | 0,973 |
| S, 25 épocas | 0,624 | 0,803 | 0,878 | 0,954 |
| S, 50 épocas | 0,690 | 0,854 | 0,928 | 0,965 |
| S, CLS + patch | — | 0,890 | — | 0,973 |
| L, CLS + patch | — | 0,924 | — | 0,978 |
| S, professor MAE | — | 0,714 | — | 0,939 |
| L, professor MAE | — | 0,763 | — | 0,955 |
| `D` (DINO) / `D-mae` | 0,987 / 0,957 | | 0,972 / 0,971 | |

O relatório fica em `report/main.tex` (carta, 11 pt), com as referências em
`report/references.bib`, as tabelas geradas em `report/tables/` e os números em
`report/numbers/`. Para o Overleaf, `bash report/make_overleaf.sh` gera `report/overleaf.zip`
(`.tex`, `.bib`, tabelas, números e todas as figuras, com os caminhos já ajustados) para
"New Project → Upload Project".

## Como a comparação é mantida justa

| Requisito da especificação | Implementação |
|---|---|
| Mesmo aluno, init e orçamento em B e C (3.4) | `train.py` único: mesma semente → mesma init; mesmas épocas, passos, batch, AdamW (lr 4e-3, escolhido pela varredura, wd 0.05, warmup 10 + cosseno), AMP |
| Mesma augmentação em C (3.1) | B e C usam o mesmo `VICRegViewTransform` (2 vistas em B, 1 em C); professor e aluno veem **a mesma vista** (redimensionada a 224 px para o professor) |
| Transform de avaliação determinístico (3.1) | `data.eval_transform`: resize + center crop + normalize, para todo encoder |
| Mesmos subconjuntos rotulados (3.1) | gerados uma vez com o código da especificação, lidos de `label_subsets.pkl` |
| Uma função de extração, uma de avaliação (3) | `extract.extract` e `probes.probe_encoder`, chamadas igualmente para A–D |
| Professor em `eval()` + `no_grad` (3.5) | `Teacher.train()` nunca sai de eval; parâmetros com `requires_grad=False` |
| Projetor descartado (3.5) | só `backbone.pt` é salvo e avaliado |
| Pré-processamento de features (3.6) | L2 → `StandardScaler` ajustado só no subconjunto de treino da sonda |
| k-NN com k = min(20, n por classe), cosseno (3.6) | `probes.knn_k` |
| C/γ escolhidos uma vez por CV em B a 100 % e congelados (3.6) | `probes tune` → `probe_hparams.json` |
| SVM RBF com subamostragem (3.6) | `eval.rbf_max_train` (10 000; o STL-10 tem só 5 000) |
| Encoder congelado nas sondas (3.6) | features extraídas uma vez e cacheadas |
| Sementes e dispersão (2) | 3 sementes S / 2 sementes L × 3 sorteios; gap "conclusivo" só se > √(σ_B² + σ_C²); execuções individuais listadas |
| Linha A com BN em `eval()` (2) | `load_encoder` + `extract` (model.eval()) |
| Custo do desvio (3.4, 6.3) | `summary.json` registra GPU-horas do treino e, à parte, do forward do professor (CUDA events) |
| Checagem de colapso (3.4) | monitor por época (std das features normalizadas) + `sanity` nas features de B |
| Mesmo esforço de ajuste em B e C (3.6) | `mo433.sweep` treina B e C com a mesma grade e as pontua por CV k-NN no split de treino; lr e épocas fazem parte do orçamento e devem ser iguais nas duas linhas |

## Orçamento de computação

Antes de fixar `dataset.n_unlabeled` e `train.epochs`, rode `python -m mo433.throughput`
na GPU que será usada. Ele estima a duração de cada um dos 20 treinos (10 principais + 10
da ablação). Se não couber, reduza nesta ordem (Seção 3.9): número de imagens não
rotuladas, depois épocas, depois resolução. Nunca reduza as sementes, e mantenha a
redução igual em B e C. Se o data loader for o gargalo (comum com 2 CPUs no Colab),
`train.aug_backend: gpu` (padrão) aplica a mesma augmentação na GPU via kornia, e
`aug_backend: lightly` usa os transforms do lightly na CPU.

## Hardware e orçamento usados

* GPU: NVIDIA GeForce RTX 5070 Ti Laptop (12 GB, driver 610.57), CPU AMD Ryzen 9 9955HX3D
  (16 núcleos / 32 threads), 30 GB RAM, EndeavourOS (Linux 7.1). Python 3.13, torch 2.15.0+cu132.
* Throughput medido (`results/stl10/throughput.json`, batch 256, AMP): loader GPU/kornia
  12 270 img/s (lightly/CPU 3 540); forward do professor a 224 px 1 851 img/s; passo B
  3 277 (S) / 1 624 (L) img/s; passo C 1 570 (S) / 1 263 (L) img/s; pico de memória ≤ 2,8 GB.
* Varredura de lr (`results/stl10/sweep/sweep_train.lr.csv`; aluno S, semente 0, 20 épocas,
  CV k-NN 5-fold no split de treino, mesma grade para B e C):

  | lr | B | C | média |
  |---|---|---|---|
  | 5e-4 | 0,433 | 0,609 | 0,521 |
  | 1e-3 | 0,465 | 0,679 | 0,572 |
  | 2e-3 | 0,509 | 0,733 | 0,621 |
  | **4e-3** | **0,529** | 0,751 | **0,640** |
  | 8e-3 | 0,439 | 0,776 | 0,608 |

  4e-3 é o melhor valor compartilhado e o ótimo de B (C ainda melhora em 8e-3), por isso
  `train.lr` passou de 1e-3 para 4e-3 nas duas linhas. A varredura usa 20 épocas, enquanto
  os treinos usam 100, então o ótimo pode mudar.
* Estimativa para os 20 treinos com 20 000 imagens e 100 épocas: 4,7 h. Cabe no orçamento
  ("poucos GPU-dias"), então `dataset.n_unlabeled` e `train.epochs` ficaram nos padrões.

## Custo de pré-treino do professor

`teacher.pretrain_gpu_hours` em `configs/stl10.yaml` é uma estimativa. Fontes: o checkpoint
liberado foi treinado por **800 épocas** em 2 nós × 8 GPUs, com 2×224² + 10×96² recortes (`args.txt` oficial e Seção 4.2 de Caron et al., 2021). A
Tabela 8 do artigo dá 72,6 h de relógio para 300 épocas nessa configuração (0,242 h/época),
ou seja, 800 × 0,242 × 16 ≈ **3 098 GPU-horas** (valor usado). O README oficial dá 2,6 dias
para 300 épocas em 16 GPUs, ou seja, ≈ 2 662 GPU-horas. Intervalo: 2 662–3 098. O artigo
não informa o modelo da GPU de treino. Em qualquer ponto do intervalo, o pré-treino é
~10⁴ vezes o custo de um treino de C (0,37–0,46 GPU-h), então a conclusão
"com o pré-treino" não depende da escolha.

## Uso de IA generativa

O uso de IA generativa no projeto está declarado em `AI_USAGE.md`.

## Estrutura

```
configs/      stl10.yaml (principal), eurosat.yaml (2º dataset), smoke.yaml (teste CPU)
src/mo433/    data, models, train, extract, probes, sanity, throughput,
              profile_models, analyze, plots, registry, config, utils,
              sweep, make_subsets, extras (experimentos extras),
              compare (CKA, por classe), latex_tables, latex_numbers
run_all.sh    comparação principal + ablação (todas as tabelas e figuras principais)
run_extras.sh experimentos extras e material do relatório
results/      tabelas, CSVs, figuras e logs de cada dataset (versionados)
report/       relatório LaTeX, references.bib, tables/, numbers/, notas/ e make_overleaf.sh
AI_USAGE.md   declaração de uso de IA generativa (para citar no relatório)
```
