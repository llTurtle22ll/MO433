# Seção 5 — Resultados (notas de apoio)

> Material de estudo, não texto do relatório. A redação, inclusive das **legendas**, é
> sua (regras do curso, node6). Os números abaixo são só para você se orientar. No texto,
> use as macros (`\accpm`, `\gap`, `\gapc`, ...), que imprimem o valor gerado pelos CSVs.
> Convenções: SVM linear salvo indicação; média ± desvio sobre sementes × sorteios.

## O que a especificação exige nesta seção

| Item | Onde na especificação | No `main.tex` |
|---|---|---|
| Tabela de resultados: encoder × fração × sonda, com parâmetros e latência | Seç. 3.8, 8 | tab:stl10-main, tab:profile |
| **Curva label-efficiency** (eixo x log, SVM linear, uma linha por encoder): "the main figure of your report" | Seç. 3.6, 3.8 | fig:stl10-labeleff |
| Painel de 4 projeções 2-D (mesmo método e parâmetros) | Seç. 3.7, 3.8 | fig:stl10-tsne |
| Ablação como grade (configuração × tamanho) com o gap C − B em cada célula; dizer o que testa, o que se esperava, o que se encontrou e se o gap muda na mesma direção nos dois tamanhos | Seç. 5 | tab:stl10-ablation, fig:stl10-ablation |
| Gap C − B (com dispersão) vs parâmetros do aluno | Seç. 1, 6.5 | fig:stl10-gap |
| Aluno L (2 sementes): mostrar as execuções individuais | Seç. 2 | tab:stl10-runs |
| Tratar resultados pequenos/subtreinados como tais | Seç. 3.9 | (no texto) |

## Checklist de cada legenda

Cada legenda deve permitir ler a figura sem o texto:

- [ ] dataset;
- [ ] sonda (e fração, se fixa);
- [ ] o que é a barra de erro / o ± (desvio sobre sementes × sorteios; n = 9 para S, 6 para L, 3 para D);
- [ ] o que significa o `*` (|gap| > √(σ_a² + σ_b²));
- [ ] as cores: A aqua, B azul, C laranja, D cinza; o tamanho é o estilo da linha;
- [ ] escala log no eixo x da curva label-efficiency.

## Organização sugerida

1. STL-10, completo: tabela principal → curva → execuções individuais → t-SNE → gap →
   ablação → custo → diagnósticos.
2. EuroSAT: as mesmas peças. O `main.tex` hoje inclui main, curva, gap, ablação e t-SNE.
   Existem também `tables/eurosat_runs`, `_worth` e `_diagnostics`.
3. Extras: uma subseção por extra, cada uma mudando **uma** coisa.

Em Resultados, **descreva** o que os números mostram. A interpretação (por quê, se vale a
pena) pode ficar na Seção 6 (Análise), para não repetir.

---

## STL-10 — números para orientação

**Tabela principal, SVM linear**

| Encoder | 1 % | 10 % | 50 % | 100 % |
|---|---|---|---|---|
| A-S | 0,179 | 0,246 | 0,302 | 0,322 |
| A-L | 0,190 | 0,246 | 0,316 | 0,348 |
| B-S | 0,520 | 0,652 | 0,712 | 0,727 |
| B-L | 0,567 | 0,683 | 0,742 | 0,761 |
| C-S | 0,709 | 0,837 | 0,875 | 0,886 |
| C-L | 0,786 | 0,881 | 0,911 | 0,921 |
| D | 0,957 | 0,979 | 0,984 | 0,987 |

- Ordem A < B < C < D em todas as frações e nos dois tamanhos.
- k-NN e RBF seguem a mesma ordem (ver tab:stl10-main).
- Detalhe a observar:
  - na RBF, C-S ≥ C-L a 1 % (0,686 vs 0,669) e a 10 % (0,835 vs 0,819); a 50 % os dois
    praticamente empatam (0,884 vs 0,882);
  - a RBF fica abaixo da SVM linear para D (0,822 vs 0,957 a 1 %).
  - Lembre que C e γ foram ajustados em B-S, o que pode desfavorecer outros encoders na
    RBF. Isso é um caveat do protocolo, que a especificação manda manter.

**Execuções individuais** (tab:stl10-runs)

- L: B-L s0/s1 = 0,763/0,758 e C-L s0/s1 = 0,924/0,919 a 100 %. As faixas de B e C não se
  sobrepõem.
- S: a amplitude entre as 3 sementes é < 0,005 a 100 %.

**Gap C − B** (tab:stl10-gap, fig:stl10-gap)

- Faixa de +0,136 a +0,219 em todas as 24 células (2 tamanhos × 4 frações × 3 sondas).
- Todas são conclusivas.
- SVM linear:

  | Tamanho | 1 % | 10 % | 50 % | 100 % |
  |---|---|---|---|---|
  | S | +0,188 ± 0,018 | +0,185 | +0,162 | +0,159 |
  | L | +0,219 ± 0,023 | +0,198 | +0,169 | +0,160 |

**t-SNE** (fig:stl10-tsne): é uma figura qualitativa. Descreva o que se vê nos 4 painéis
(separação das classes) sem tirar conclusões quantitativas. A Seç. 3.7 a chama de "for
qualitative inspection".

**Ablação** (tab:stl10-ablation, fig:stl10-ablation): 50 % vs 100 % dos dados não
rotulados.

- O que testa: se a vantagem de C cresce ou diminui com o orçamento (Seç. 5).
- O que se esperava (hipótese da especificação, Seç. 1): C vence mais quando há menos
  dados.
- Gap C − B, SVM linear:

  | Fração | S, 100 % | S, 50 % | L, 100 % | L, 50 % |
  |---|---|---|---|---|
  | 1 % | +0,188 | +0,210 | +0,219 | +0,257 |
  | 10 % | +0,185 | +0,183 | +0,198 | +0,207 |
  | 50 % | +0,162 | +0,168 | +0,169 | +0,174 |
  | 100 % | +0,159 | +0,167 | +0,160 | +0,164 |

- Para dizer se a diferença entre 50 % e 100 % é maior que a dispersão, compare o gap e o
  ± das duas configurações, que estão nas macros
  `\gap{stl10}{C-S-data50}{B-S-data50}{svm}{f}` e `\gap{stl10}{C-S}{B-S}{svm}{f}`. Uma
  mudança de 0,01 com ± 0,02 não é conclusiva.
- Direção: compare célula a célula se S e L mudam no mesmo sentido (a Seç. 5 pede isso
  explicitamente). Em S a 10 %, o gap com 50 % é ligeiramente **menor**.

**Custo** (tab:stl10-worth)

- GPU-h por treino: B-S 0,218, C-S 0,374 (0,272 do professor), B-L 0,391, C-L 0,463.
- Ganho sobre A por GPU-h, sem contar o pré-treino, a 100 %: S tem B 1,86 e C 1,51; L tem
  B 1,06 e C 1,24.
- Com o pré-treino (3 098 GPU-h), C cai para ≈ 0,0002 em todas as células.

**Diagnósticos** (tab:stl10-diag)

| Encoder | NMI | ARI | Posto efetivo |
|---|---|---|---|
| A-S | 0,08 | | 5,9 |
| B-S | 0,42 | | 43 |
| B-L | 0,46 | | 63 |
| C-S | 0,58 | | 71 |
| C-L | 0,71 | | 116 |
| D | 0,90 | 0,88 | 128 |

- std × √d: B (0,62–0,67) é **maior** que C (0,47–0,55). Ou seja, a ordem do std não
  segue a ordem das sondas.

## EuroSAT — números para orientação

**Tabela principal, SVM linear**

| Encoder | 1 % | 10 % | 50 % | 100 % |
|---|---|---|---|---|
| A-S | 0,468 | 0,612 | 0,660 | 0,670 |
| A-L | 0,442 | 0,615 | 0,687 | 0,705 |
| B-S | 0,885 | 0,928 | 0,946 | 0,949 |
| B-L | 0,906 | 0,936 | 0,949 | 0,954 |
| C-S | 0,907 | 0,951 | 0,968 | 0,972 |
| C-L | 0,918 | 0,956 | 0,968 | 0,973 |
| D | 0,893 | 0,944 | 0,965 | 0,972 |

- A linha A é muito mais forte que no STL-10 (0,67 vs 0,32 a 100 %).
- C ≥ D em todas as frações. O gap C − D é positivo e conclusivo, exceto C-S a 100 %
  (+0,0002, inconclusivo). Fonte: `extras/mae_gaps.csv`, linhas C vs D.

**Gap C − B**

| Tamanho | Sonda | 1 % | 10 % | 50 % | 100 % |
|---|---|---|---|---|---|
| S | SVM linear | +0,022 | +0,022 | +0,023 | +0,023 |
| L | SVM linear | +0,011 ± 0,010 | +0,021 | +0,018 | +0,019 |

- Exceções:

  | Tamanho | Fração | Sonda | Gap | Situação |
  |---|---|---|---|---|
  | L | 1 % | k-NN | −0,006 ± 0,006 | conclusivo, a favor de B |
  | L | 1 % | RBF | −0,068 ± 0,016 | conclusivo, a favor de B |
  | L | 10 % | RBF | −0,003 | inconclusivo |
  | S | 1 % | k-NN | +0,007 ± 0,009 | inconclusivo |

- Na RBF a 1 %, C-L (0,763) e D (0,757) ficam bem abaixo de B-L (0,831). Veja o caveat de
  C/γ ajustados em B-S, na Seção 3.

**Ablação**, gap C − B na SVM linear, 100 % → 50 % dos dados:

| Fração | S | L |
|---|---|---|
| 1 % | +0,022 → +0,051 | +0,011 → +0,045 |
| 10 % | +0,022 → +0,041 | +0,021 → +0,037 |
| 50 % | +0,023 → +0,039 | +0,018 → +0,030 |
| 100 % | +0,023 → +0,039 | +0,019 → +0,031 |

- O gap cresce com 50 % em todas as células, nos dois tamanhos.

**Custo, sem pré-treino**: o ganho sobre A por GPU-h é maior em B nos dois tamanhos e em
todas as frações (ex.: S a 100 %, B 1,29 vs C 0,81).

**Diagnósticos**

- NMI: B-S 0,75, B-L 0,76, C-S 0,80, C-L 0,81, D 0,76. D fica abaixo de C e empata com B.
- Posto efetivo: D 81, C-L 71, B-L 43.

## Extras (STL-10; o EuroSAT tem as mesmas tabelas em `results/eurosat/extras/`)

1. **Tamanhos XS/S/M/L** (fig:extra-sizes, tab:extra-sizes; 3 sementes em XS/M)
   - SVM linear a 100 %:

     | Tamanho | B | C |
     |---|---|---|
     | XS | 0,701 | 0,857 |
     | S | 0,727 | 0,886 |
     | M | 0,740 | 0,905 |
     | L | 0,761 | 0,921 |

   - Gap a 1 %: +0,178 / +0,188 / +0,208 / +0,219.
   - Gap a 100 %: +0,157 / +0,159 / +0,165 / +0,160.
   - EuroSAT, gap a 100 %: +0,027 / +0,023 / +0,017 / +0,019. A 1 %, M é inconclusivo
     (+0,012 ± 0,014).
2. **Épocas 25/50/100** (fig:extra-epochs; aluno S)
   - STL-10, SVM linear a 100 %:

     | Épocas | B | C | Gap C − B |
     |---|---|---|---|
     | 25 | 0,624 | 0,803 | +0,180 |
     | 50 | 0,690 | 0,854 | +0,164 |
     | 100 | 0,727 | 0,886 | +0,159 |

   - EuroSAT, gap a 100 %: +0,076 / +0,037 / +0,023.
   - Custo por treino: proporcional às épocas (B-S-ep25 0,054 GPU-h; C-S-ep25 0,093).
3. **Patch tokens** (fig:extra-patch)
   - STL-10, C-S-patch vs C-S: −0,040 a 1 % (conclusivo, pior) e +0,0045 a 100 %
     (conclusivo).
   - STL-10, C-L-patch vs C-L: −0,032 a 1 % e +0,003 a 100 % (inconclusivo).
   - EuroSAT: diferenças de 0,000 a +0,006, a maioria inconclusiva.
   - O custo é praticamente igual ao de C.
   - std × √d cai para ~0,20 nas variantes patch (C: 0,47–0,55), e o NMI também cai.
4. **Professor MAE** (fig:extra-mae)
   - D-mae: 0,957 a 100 % no STL-10 (D: 0,987) e 0,971 no EuroSAT (D: 0,972).
   - STL-10, 100 %: C-S-mae 0,714 (< B-S 0,727, conclusivo) e C-L-mae 0,763 (≈ B-L 0,761,
     inconclusivo).
   - EuroSAT, 100 %: C-S-mae 0,939 (< B-S 0,949) e C-L-mae 0,955 (≈ B-L, inconclusivo).
   - Custo: C-S-mae 0,96 GPU-h por treino, sendo 0,85 do professor (DINO: 0,37 / 0,27).
   - NMI de C-mae ≈ 0,27–0,28 no STL-10, abaixo de B.
5. **CKA e recall por classe** (fig:cka, fig:perclass)
   - CKA com D no STL-10: B-S 0,52, B-L 0,56, C-S 0,66, C-L 0,72. O CKA de C-mae com D-mae
     é 0,66.
   - CKA entre D e D-mae: 0,55 no STL-10 e 0,66 no EuroSAT.
   - STL-10, as classes com mais diferença entre B-S e C-S: dog (0,48 → 0,79), bird (0,64 →
     0,89) e monkey (0,65 → 0,88). As menores: car (0,90 → 0,95) e ship (0,90 → 0,96).
   - EuroSAT: a maior diferença é Highway (0,90 → 0,95).
6. **Latência na CPU, 1 thread, lote 1**: S 3,4 ms, L 9,3 ms, resnet18 12,2 ms, D 73,6 ms,
   D-mae 271 ms.

## Depois de escrever

Mande as legendas e o texto. Eu confiro cada número contra os CSVs, verifico se a legenda
basta para ler a figura e reviso a clareza.
