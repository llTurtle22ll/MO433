# Contexto do projeto MO433 (para continuar em outra máquina)

Este arquivo resume a conversa em que o repositório foi criado (2026-11-05/06). O Claude
Code o carrega automaticamente; ele também serve de referência para quem retomar o
projeto.

## Preferências do usuário

* **Pedir aprovação antes de instalar qualquer pacote via `pacman`.** Pacotes Python vão
  no venv do projeto (`uv`), sem necessidade de pedir.
* Comunicação em português. Código e comentários em inglês; README e documentos do
  curso em português.
* Commits livres na branch de trabalho (`projeto-pipeline`), autorizados em 2026-11-09;
  **push só quando o usuário pedir**. Nada direto na `main`. Autor git: llTurtle22ll.

## O projeto

Disciplina MO433 (UNICAMP, 2S2026, Prof. Alexandre X. Falcão). A especificação está em
`mo433_project_specification.pdf`: "Distilling Unsupervised Representations into Small
Models". Pergunta: destilar um ViT auto-supervisionado congelado numa convnet pequena (linha
**C**) é melhor do que treinar a mesma convnet diretamente com um método auto-supervisionado
(linha **B**), com orçamento igual? Referências: **A** (aluno com init aleatória, BN em
`eval()`) e **D** (o professor congelado). A hipótese: C vence com aluno pequeno e pouco
dado/época; B alcança ou supera com aluno maior e mais dados. "Valer a pena" = acurácia
ganha por GPU-hora total, contando o custo de pré-treino publicado do professor.

Requisitos-chave da especificação (o README tem a tabela completa, ligando cada um ao código):
* Dois tamanhos de aluno (mesma regra de escala), cada um com B e C. 3 sementes para o
  pequeno e 2 para o grande (A, B e C), média ± desvio.
* Mesmo orçamento em B e C: épocas, passos, batch e otimizador. Mesma augmentação em C,
  com professor e aluno vendo a mesma vista. Projetor descartado.
* Sondas: k-NN (cosseno, k = min(20, n por classe)), SVM linear e SVM RBF, nas frações
  1/10/50/100 %, com 3 sorteios estratificados gerados uma única vez. Features passam por L2 e
  depois `StandardScaler` (ajustado no treino da sonda). C/γ escolhidos uma vez por CV em B a
  100 % e congelados.
* k-means NMI/ARI, projeção 2-D (painel de 4), tabela com parâmetros e latência, curva
  label-efficiency, gap C−B vs parâmetros.
* Ablação obrigatória (escolhida): quantidade de dados não rotulados, 50 % vs 100 %, nos dois
  tamanhos, B e C.
* Seção "Analyze" (6 perguntas) a ser respondida no relatório.

## Regras do curso (página https://www.ic.unicamp.br/~afalcao/mo433/node4.html e subseções)

* Nota: M = (N_projeto + N_prova)/2. Prova teórica em 18/11/2026 (quarta), sala CC52,
  16h–18h. A: [8,5;10], B: [7;8,5), C: [5;7), D: [0;5).
* Projeto avaliado por: qualidade do relatório e qualidade do código (C ou Python),
  incluindo a documentação.
* **Relatório** (node5): formato carta (Letter), fonte 11 pt, com figuras, tabelas,
  gráficos e referências. A capa traz o nome da disciplina, nome, RA e data de entrega,
  seguidos de um resumo das técnicas e dos principais resultados. Depois: literatura
  estudada, dificuldades, soluções propostas, algoritmos implementados e resultados com
  ilustrações e discussão. A última página traz a conclusão e sugestões de melhoria.
  Prazo e tamanho a anunciar.
* **IA generativa** (node6): permitida no código, mas deve ser documentada e citada no 
  relatório, indicando quais trechos ou etapas tiveram apoio. **Proibida na redação do
  relatório** (exceto para revisar o texto) e na prova. Ver `AI_USAGE.md`.
-  **Não escrever o relatório pelo aluno.**
* Plágio ou fraude: nota final zero para todos os envolvidos (node7), além da Cláusula de
  Honestidade e Lisura Acadêmica (node8).
* Leituras obrigatórias a citar: SimCLR, BYOL, DINO, VICReg, I-JEPA, MAE; Hinton et al.
  (KD); SEED, CompRess, DisCo; e ao menos um trabalho de destilação ViT→convnet.

## Decisões tomadas (os padrões da especificação)

| Item | Escolha |
|---|---|
| Dataset | STL-10, 96 px. Não rotulado: subconjunto fixo de 20 000 das 100 000 (seed 0). Sondas no `train` (5 000), teste no `test` (8 000). Viés ImageNet documentado; `configs/eurosat.yaml` como 2º dataset |
| Professor | `timm: vit_small_patch16_224.dino` (21,7 M, 384-d, token CLS), 224 px, fp16 sob `no_grad` |
| Linha B | VICReg (lightly), expander 3×2048, λ=25, μ=25, ν=1. As duas vistas passam juntas pelo backbone |
| Linha C | projetor Linear→BN1d→GELU→Linear(384), perda 1 − cosseno |
| Aluno | convnet residual própria: stem 3×3/s2 + 3×3/s1, 4 estágios × 2 blocos básicos, larguras (w,2w,4w,8w), GAP, último BN de cada bloco zerado. **S: w=24 → 1,58 M params, 192-d, 0,38 GFLOPs; L: w=48 → 6,31 M, 384-d, 1,50 GFLOPs** |
| Otimização (B = C) | AdamW, lr 4e-3 (varredura 2026-11-09; era 1e-3), wd 0,05 (sem wd em BN/bias), warmup 10 ép. + cosseno até 1 % do lr, batch 256, 100 épocas, AMP fp16, channels_last |
| Augmentação | parâmetros do `VICRegViewTransform` do lightly (sigmas do blur (0,2; 2,0)). Backend `gpu` (kornia, padrão) ou `lightly` (CPU) |
| Sementes | S: 0, 1, 2; L: 0, 1 |

## Estado atual (2026-11-09)

* Máquina atual: RTX 5070 Ti Laptop 12 GB, Ryzen 9 9955HX3D, 30 GB RAM, EndeavourOS;
  venv `.venv` (Python 3.13, torch 2.15.0+cu132). STL-10 em `data/stl10_binary/`, baixado de
  `cs.stanford.edu` (o `ai.stanford.edu` recusa conexão).
* Feito: `make_subsets`; `sanity D` passou (k-NN 98,5 %, NMI 0,90); `throughput` (4,7 h
  estimadas para os 20 treinos, então 20 000 imagens e 100 épocas foram mantidos); varredura
  de lr (5e-4…8e-3, escolhido 4e-3); `teacher.pretrain_gpu_hours = 3098` (estimativa, ver
  comentário na config).
* Bugs corrigidos: `TrainStream` (yield dentro de `no_grad` desligava o autograd com o backend
  gpu) e parsing de `5e-4` no YAML. Detalhes em `AI_USAGE.md`.
* **Estudo completo concluído** (`SKIP_THROUGHPUT=1 bash run_all.sh configs/stl10.yaml`, log em
  `results/stl10/run_all.log`): 20 treinos, 5,21 GPU-horas medidas, todos os B passaram
  no checador de colapso. Resultados em `results/stl10/tables.md` e `figures/`.
  Resumo (SVM linear, 100 % rótulos): B-S 0,727, C-S 0,886, B-L 0,761, C-L 0,921, D 0,987.
  Gap C−B conclusivo (≈ +0,14…+0,22) em todos os tamanhos, frações e sondas; na
  ablação, o gap é um pouco maior com 50 % dos dados.
* **EuroSAT concluído** (`bash run_all.sh configs/eurosat.yaml`, mesmo lr 4e-3, sem nova
  varredura): 20 treinos, 5,19 GPU-h, todos os B passaram no checador. Professor: k-NN 96,0 %,
  NMI 0,76. SVM linear a 100 %: B-S 0,949, C-S 0,972, B-L 0,954, C-L 0,973, D 0,972 (C ≈ D).
  Gap C−B pequeno (≈ +0,01…+0,02, quase sempre conclusivo; k-NN L 1 % favorece B por −0,006)
  e cerca de 2× maior com 50 % dos dados. Por GPU-hora (sem o pré-treino), B rende mais nos
  dois tamanhos. No EuroSAT as imagens das sondas fazem parte do conjunto não rotulado
  (não há split separado).
* Custo do professor conferido: intervalo 2 662–3 098 GPU-h (README oficial vs Tabela 8),
  3 098 usado (ver comentário na config).
* Commits na `projeto-pipeline`, que foi enviada e mergeada na `main` em 2026-11-10 (a pedido do usuário). Push só quando ele pedir.

* **Extras concluídos (2026-11-10/11):** `run_extras.sh` no STL-10 e no EuroSAT (tamanhos
  XS/M, 25/50 épocas, patch tokens, professor MAE ViT-B/16), 34 treinos e ~11,8 GPU-h por
  dataset, todos os B passaram no checador. Saídas em `results/<ds>/extras/` e
  `results/<ds>/report/` (CKA, por classe, latência na CPU); resumo numérico no README.
  Esqueleto LaTeX sem texto em `report/`, tabelas em `report/tables/` (gerar de novo com
  `python -m mo433.latex_tables`). Custo do MAE estimado em 2 511 GPU-h (ver config).
  O MAE tem posto efetivo muito baixo (6 no STL-10, 3,6 no EuroSAT, contra 128 do DINO);
  a destilação dele usou a mesma perda 1 − cosseno do DINO (sem centrar/padronizar alvos).

## Próximos passos

1. Analisar `results/stl10/tables.md` e `figures/` (seção "Analyze" da especificação).
2. Comparar STL-10 (viés ImageNet) com EuroSAT (fora do ImageNet) na discussão.
3. O aluno escreve o relatório (veja as regras acima).

## Ambiente da máquina original

Arch Linux, i7-9750H, 15 GB RAM, GTX 1050 Max-Q 3 GB sem driver NVIDIA (só serviu para o
smoke test na CPU).

## Detalhes de implementação que vale lembrar

* Nomes de encoder: `A-S-s0`, `B-L-s1`, `C-S-s2-data50` (ablação), `D`. Os treinos ficam em
  `runs/<ds>/<nome>/` (`backbone.pt`, `log.csv`, `summary.json` com GPU-horas e o tempo de
  forward do professor medido à parte), as features em `features/<ds>/<nome>.npz` e os
  resultados em `results/<ds>/` (`tables.md`, CSVs, `figures/`).
* `Teacher.forward` recebe a imagem normalizada com as estatísticas do ImageNet em qualquer
  resolução: redimensiona para 224 (bicúbico) e renormaliza se o checkpoint usar outras
  estatísticas.
* A ablação usa um **prefixo** do subconjunto não rotulado (50 % ⊂ 100 %). Com as mesmas
  épocas, 50 % significa metade dos passos (B e C continuam pareados).
* Por passo, B faz forward de 2 vistas e C de 1 vista (mesmo batch e mesmo número de
  passos). Isso está registrado em `summary.json`.
* Gap C−B "conclusivo" somente se |gap| > √(σ_B² + σ_C²). A dispersão inclui sementes × sorteios.
* Cores das figuras: A aqua, B azul, C laranja, D cinza; tamanho do aluno codificado pelo
  estilo de linha.
