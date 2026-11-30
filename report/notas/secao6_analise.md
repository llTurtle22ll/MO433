# Seção 6 — Análise (notas de apoio)

> Material de estudo, não texto do relatório. As **respostas e a argumentação são suas**
> (regras do curso, node6). Para cada pergunta da especificação (Seç. 6) há: os dados que
> servem a ela, as comparações que valem a pena fazer, os cuidados exigidos e perguntas
> para guiar o raciocínio. Os números de referência estão em `secao5_resultados.md`.

## Regras gerais da especificação

- **Diferença menor que a dispersão = inconclusiva** (Seç. 2). Use `\gapc` para não errar.
- **L tem 2 sementes**: seja mais cauteloso ao chamar algo de conclusivo e cite as
  execuções individuais (Seç. 2).
- **O método de B condiciona a conclusão**: "state it alongside every conclusion" (Seç. 1).
  Cada afirmação sobre C vs B vale "com VICReg em B".
- **Caveat objetivo × fonte** (Seç. 2.1): o gap mistura o efeito da destilação com o da
  troca de objetivo (cosseno vs VICReg).
- **Escala pequena**: com resultados ruidosos e subtreinados, não superinterprete gaps
  pequenos (Seç. 3.9 e 6.6).
- **Dois datasets**: o STL-10 tem viés ImageNet, a favor de C e D; o EuroSAT está fora
  desse domínio. Compare as respostas nos dois.

---

## 6.1 A destilação vence o treino direto?

> "Does distillation beat direct training? At which label fraction does the answer change?
> Is the difference larger than the seed-to-seed spread?"

**Dados**

- `tab:stl10-gap` e `tab:eurosat-gap`; macros `\gap{<ds>}{C-S}{B-S}{svm|knn|rbf}{1|10|50|100}`
  e `\gapc{...}`.
- Para separar "a destilação ajudou" de "qualquer pré-treino ajudou" (Seç. 2), use a linha
  A: `\gap{<ds>}{B-S}{A-S}{svm}{f}` e `\gap{<ds>}{C-S}{A-S}{svm}{f}`.
- Execuções individuais do L: `tab:stl10-runs`.

**Comparações úteis**

- STL-10: as 24 células do gap C − B são todas positivas e conclusivas.
- EuroSAT: o gap tem ~1/8 do tamanho, e há células inconclusivas ou a favor de B.
  - Veja **quais** células: L a 1 % na k-NN e na RBF, L a 10 % na RBF, S a 1 % na k-NN.
  - Veja **em quais frações e sondas** elas aparecem.
- O gap muda com a fração? No STL-10, compare 1 % com 100 % em cada tamanho.
- A sonda importa? A RBF usa C/γ ajustados em B-S. Pense se isso pode explicar parte das
  exceções do EuroSAT (D também cai na RBF a 1 %).

**Perguntas-guia**

- "A resposta muda em alguma fração?" Responda separadamente por dataset e por sonda.
- No EuroSAT, D ≈ C. Se o próprio professor não supera B por muito, o que C poderia
  herdar dele?
- O viés ImageNet do STL-10 explica parte do gap grande? O EuroSAT ajuda a responder isso?
- Como o caveat objetivo × fonte limita o que você pode afirmar?

## 6.2 Quanto do professor sobrevive à compressão?

> "How much of the teacher survives compression (C vs. D), at what cost in parameters and
> latency?"

**Dados**

- Retenção C/D: seção "How much of the teacher survives" em `results/<ds>/tables.md`.
  - STL-10, SVM linear: C-S de 0,74 (1 %) a 0,90 (100 %); C-L de 0,82 a 0,93.
  - EuroSAT: ≥ 1,00 em todas as frações.
- Gaps C − D: `\gap{stl10}{C-S}{D}{svm}{1}`, `\gap{<ds>}{C-L}{D}{svm}{f}`.
- **Custo**

  | Medida | S | L | D |
  |---|---|---|---|
  | Parâmetros (`\prof`) | 1,58 M (7 % de D) | 6,31 M (29 %) | 21,7 M |
  | GFLOPs | 0,38 | 1,50 | 9,20 |
  | Latência GPU, lote 1 (`\prof{stl10}{X}{gpulat1}`) | 0,50 ms | 0,75 ms | 3,44 ms |
  | Latência CPU, 1 thread, lote 1 (`cpulat1`) | 3,4 ms | 9,3 ms | 73,6 ms |

  Na CPU com 16 threads (`cpulat16`), use a macro.
- Similaridade: `\cka{<ds>}{C-S}{D}` e `\cka{<ds>}{C-L}{D}` (fig:cka). Por classe:
  `\pclass{stl10}{C-S}{dog}` etc. (fig:perclass).

**Comparações úteis**

- A retenção depende da fração? Compare 1 % com 100 %.
- Ganho de tamanho de S para L: quanto da distância até D ele fecha, e a que custo de
  latência?
- Quais classes concentram a perda no STL-10? Animais (cat, dog, bird) vs veículos.
- O EuroSAT com C ≥ D: o que significa um aluno igualar ou superar o professor numa sonda?
  Pense na dimensão das features, no domínio e no fato de que o aluno foi treinado
  justamente nas imagens do dataset.

**Perguntas-guia**

- A comparação de latência é justa? D roda a 224 px e os alunos a 96 px. Isso faz parte
  do custo real de uso.

## 6.3 O desvio pelo professor compensa?

> "...Account for this (the teacher's published pretraining cost plus your distillation
> GPU-hours) when you judge whether the detour was worth it."

**Dados**

- `tab:stl10-worth`, `results/eurosat/worth_it.csv`.
- Macros `\worth{<ds>}{S|L}{f}{Bgain|Cgain|Bgpuh|Cgpuh|Bpergpuh|Cpergpuh|Cpergpuhpre}`.
- Pré-treino: `\fact{stl10}{teacher_pretrain_gpuh}` (3 098, estimativa; intervalo
  2 662–3 098). MAE: `\fact{stl10}{mae_pretrain_gpuh}` (2 511).
- Forward do professor dentro do treino de C: `\cost{<ds>}{C-S}{teacherh}` (~0,27 de
  ~0,37 GPU-h).
- Custo total medido do estudo: `\cost{<ds>}{total}{all}` (~17 GPU-h por dataset).

**Comparações úteis**

- Sem o pré-treino:
  - STL-10: B rende mais por GPU-h no S, e C rende mais no L.
  - EuroSAT: B rende mais nos dois tamanhos.
- Com o pré-treino, C cai para ~0,0002 de ganho por GPU-h, várias ordens de grandeza abaixo
  de B.
- O ganho bruto (`Cgain` − `Bgain`) é o que C entrega a mais. O custo extra é o forward do
  professor mais a fração do pré-treino que você atribuir a este uso.

**Perguntas-guia**

- O pré-treino é custo afundado e reaproveitável: um checkpoint público serve a muitos
  alunos, tarefas e pessoas. Faz sentido cobrar o custo inteiro de um único aluno?
- Quantos alunos ou tarefas seriam necessários para amortizá-lo até a eficiência de B?
  Faça a conta você mesmo com os números do `\worth`.
- A métrica "acurácia ganha sobre A por GPU-h" tem limitações: ela é linear, mas a
  acurácia satura. Discuta se é a métrica certa.
- No EuroSAT, o desvio compensa mesmo sem contar o pré-treino? E no STL-10, o viés
  ImageNet "infla" o valor do desvio?

## 6.4 Os diagnósticos não supervisionados concordam com as sondas?

> "Do the unsupervised diagnostics agree with the probes? If two encoders score the same
> on the SVM but their k-means NMI differs, what changed?"

**Dados**

- `tab:stl10-diag`; `\diag{<ds>}{grupo}{nmi|ari|erank|std}` e `\diagpm`.
- Extras: `results/<ds>/extras/diagnostics_extras.csv`.

**Pares com SVM parecida e NMI diferente** (são os candidatos para a 2ª parte da pergunta)

| Par | Dataset | SVM a 100 % | NMI |
|---|---|---|---|
| C-S-patch × C-S | STL-10 | 0,890 × 0,886 | 0,53 × 0,58 |
| C-L-mae × B-L | STL-10 | 0,763 × 0,761 | 0,28 × 0,46 |
| C-L-patch × C-L | STL-10 | 0,924 × 0,921 | 0,61 × 0,71 |
| D × C-L | EuroSAT | 0,972 × 0,973 | 0,76 × 0,81 |
| D × B-L | EuroSAT | 0,972 × 0,954 | 0,76 × 0,76 |

Na última linha a SVM é diferente e o NMI é igual: é o caso inverso.

**O que mais olhar em cada par**

- std × √d: as variantes patch caem para ~0,20.
- Posto efetivo: D-mae tem 6, C-mae 35–47 e C 71–116.
- CKA com o professor.
- Gap linear vs RBF (separabilidade linear, Seç. 3.6).

**Perguntas-guia**

- O k-means com k = nº de classes mede clusters compactos e isotrópicos. A SVM linear
  mede separabilidade por hiperplanos. Que geometria do embedding daria SVM alta com NMI
  baixo? Pense em classes separáveis mas alongadas, em poucas direções dominantes e em
  variância concentrada.
- Em geral, a ordem do NMI segue a das sondas (A < B < C < D no STL-10)? E o std × √d? No
  STL-10, B tem std maior que C e acurácia menor.

## 6.5 O gap C − B muda com o tamanho do aluno?

> "Does the C-versus-B gap change with the size of the student? Plot the gap (with its
> spread) against the number of student parameters, and say whether B overtakes C for
> larger students and at which label fraction."

**Dados**

- fig:stl10-gap (2 tamanhos) e `sizes_gap_vs_params.png` (4 tamanhos: XS 0,70 M, S 1,58,
  M 2,80, L 6,31).
- `\gap{<ds>}{C-XS|C-S|C-M|C-L}{B-...}{svm}{f}`; tabela `tables/<ds>_extra_sizes`.

**Comparações úteis**

- Gap C − B, SVM linear:

  | Dataset | Fração | XS | S | M | L |
  |---|---|---|---|---|---|
  | STL-10 | 1 % | +0,178 | +0,188 | +0,208 | +0,219 |
  | STL-10 | 100 % | +0,157 | +0,159 | +0,165 | +0,160 |
  | EuroSAT | 1 % | +0,031 | +0,022 | +0,012 (inconcl.) | +0,011 |
  | EuroSAT | 100 % | +0,027 | +0,023 | +0,017 | +0,019 |

- Olhe a **tendência** e se ela é maior que a dispersão. Diferenças entre tamanhos
  vizinhos de 0,002–0,006 provavelmente não são.
- A hipótese da especificação: C vence com aluno pequeno, e B alcança com aluno maior.
  Confronte com cada dataset separadamente.

**Perguntas-guia**

- "B overtakes C?" Em alguma combinação de tamanho, fração e sonda isso acontece? No
  EuroSAT, veja L a 1 % na k-NN e na RBF.
- A faixa de tamanhos (0,7–6,3 M, ~9×) é suficiente para ver um cruzamento? O que
  extrapolar e o que não extrapolar?
- O L tem só 2 sementes. A conclusão sobre o maior aluno depende dele?

## 6.6 Poucas épocas e poucos dados

> "Depending on the size of the encoder you choose, training for only a few epochs or on
> small amounts of data could produce poor results. In the report, always analyze your
> results with this in mind."

**Dados**

- Ablação 50 % (tab:stl10-ablation, tab:eurosat-ablation).
- Épocas 25/50/100 (fig:extra-epochs; `\gap{<ds>}{C-S-ep25}{B-S-ep25}{svm}{f}`).
- Orçamento: `\fact{stl10}{epochs}` épocas, `\fact{stl10}{n_unlabeled}` imagens, ~0,2–0,5
  GPU-h por treino.
- O DINO foi pré-treinado com 1,28 M imagens e 800 épocas.

**Comparações úteis**

- B e C ainda estavam melhorando com 100 épocas?
  - STL-10, B-S: 0,624 → 0,690 → 0,727 (25 → 50 → 100 épocas).
  - STL-10, C-S: 0,803 → 0,854 → 0,886.
  - A curva de B parece saturar?
- Gap vs épocas: STL-10 +0,180 / +0,164 / +0,159; EuroSAT +0,076 / +0,037 / +0,023.
- Gap vs dados (ablação): é a mesma direção do eixo épocas?
- Na ablação, 50 % dos dados com as mesmas épocas também significa metade dos passos. Os
  dois eixos (dados e épocas) estão confundidos com o número de passos.

**Perguntas-guia**

- O quanto B está subtreinado em relação ao que o VICReg alcança na literatura (artigo, confira:
  ImageNet, 1 000 épocas)? Isso afeta a força de B e, portanto, o gap.
- Com mais épocas e dados, a tendência sugere que o gap continuaria caindo? Até onde dá
  para extrapolar com 3 pontos?

---

## Depois de escrever

Mande cada resposta. Eu confiro se cada afirmação está apoiada pelos números (e se é
conclusiva pelo critério), se os caveats exigidos aparecem e reviso a clareza.
