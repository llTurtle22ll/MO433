# Contexto do projeto MO433 (para continuar em outra máquina)

Este arquivo resume a conversa em que o repositório foi criado (2026-11-05/06). O Claude
Code o carrega automaticamente; ele também serve de referência para quem retomar o
projeto.

## Preferências do usuário

* **Pedir aprovação antes de instalar qualquer pacote via `pacman`.** Pacotes Python vão
  no venv do projeto (`uv`), sem necessidade de pedir.
* Comunicação em português. Código e comentários em inglês; README e documentos do
  curso em português.
* Commits só quando pedido. Trabalho em branch (`projeto-pipeline`), não direto na `main`.
  Autor git: llTurtle22ll.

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
  **Não escrever o relatório pelo aluno.**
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
| Otimização (B = C) | AdamW, lr 1e-3, wd 0,05 (sem wd em BN/bias), warmup 10 ép. + cosseno até 1 % do lr, batch 256, 100 épocas, AMP fp16, channels_last |
| Augmentação | parâmetros do `VICRegViewTransform` do lightly (sigmas do blur (0,2; 2,0)). Backend `gpu` (kornia, padrão) ou `lightly` (CPU) |
| Sementes | S: 0, 1, 2; L: 0, 1 |

## Estado atual

* Código completo em `src/mo433/` (veja README → "Reprodução"). Commit `e6d00ea` na branch
  `projeto-pipeline` (sem merge na `main` e sem push).
* **Verificado:** smoke test completo na CPU (`bash run_all.sh configs/smoke.yaml`, dados
  sintéticos + professor DINO real). A retomada de treino interrompido funciona. A
  augmentação kornia é estatisticamente equivalente à do lightly. A leitura por memmap do
  `unlabeled_X.bin` do STL-10 foi conferida contra o leitor do torchvision.
* **Não verificado:** execução com o STL-10 real. O servidor `ai.stanford.edu` recusou
  conexão a partir do sandbox da máquina original. Se falhar, baixe `stl10_binary.tar.gz`
  manualmente e extraia em `data/stl10_binary/`.
* **Nenhum experimento real foi rodado; não existem resultados para o relatório.**

## Próximos passos

1. Instalar: `uv venv --python 3.13 .venv && source .venv/bin/activate && uv pip install -e .`
   (no Colab: `pip install -q -e .`).
2. Na GPU: `python -m mo433.make_subsets --config configs/stl10.yaml`, depois
   `python -m mo433.sanity --config configs/stl10.yaml --encoder D`. O professor precisa
   passar: k-NN bem acima do acaso, std do embedding não colapsado, NMI > 0,1.
3. `python -m mo433.throughput --config configs/stl10.yaml` para fixar `dataset.n_unlabeled`
   e `train.epochs`, de modo que os 20 treinos (10 principais + 10 da ablação) caibam no
   orçamento. Se não couber, reduza nesta ordem: imagens, depois épocas, depois resolução.
   Nunca reduza as sementes.
4. Opcional: `python -m mo433.sweep --config configs/stl10.yaml --param train.lr --values 5e-4 1e-3 2e-3 --epochs 20`
   (mesma grade para B e C; o lr escolhido deve ser o mesmo nas duas linhas).
5. `bash run_all.sh configs/stl10.yaml` (idempotente e retomável). Para persistir no Colab,
   use `--set paths.runs=/content/drive/...`.
6. Preencher `teacher.pretrain_gpu_hours` em `configs/stl10.yaml` com o custo publicado no
   artigo do DINO (Caron et al., 2021). Não foi preenchido porque o valor não foi confirmado.
7. Registrar o hardware usado. Atualizar `AI_USAGE.md` com as alterações feitas.
8. O aluno escreve o relatório (veja as regras acima).

## Ambiente da máquina original

Arch Linux, i7-9750H (12 threads), 15 GB RAM, GTX 1050 Max-Q **3 GB sem driver NVIDIA**
(abaixo dos 8–12 GB pedidos; recomenda-se Colab/Kaggle). Python 3.14 no sistema; o venv
usa Python 3.13 via `uv` (torch 2.15 CPU, timm 1.0.31, lightly 1.6, kornia 0.9,
scikit-learn 1.9).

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
