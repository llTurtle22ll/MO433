# Seção 8 — Conclusão e sugestões de melhoria (notas de apoio)

> Material de estudo, não texto do relatório. A conclusão é sua (regras do curso, node6).

## O que o curso exige

- A **última página** traz a conclusão e as sugestões de melhoria (node5). O `main.tex` já
  tem `\clearpage` antes da seção. Verifique no PDF se conclusão e sugestões cabem numa
  página.
- A especificação (Seç. 1) define a contribuição esperada: "a controlled, budget-matched
  test of this hypothesis". A conclusão deve dizer se a hipótese se confirmou, em que
  condições, e sob quais caveats.

## Checklist da conclusão

- [ ] Retomar a pergunta (C vs B com orçamento igual) e a hipótese da especificação: C vence
      com aluno pequeno e pouco dado; B alcança com aluno maior e mais dado.
- [ ] Uma frase de resposta **por dataset**. O STL-10 e o EuroSAT mostram magnitudes muito
      diferentes, e a hipótese pode ter respostas diferentes em cada um.
- [ ] A dependência de tamanho do aluno, de dados e de épocas (ablação e extras),
      formulada só pelo que foi conclusivo.
- [ ] O "vale a pena?" com e sem o custo de pré-treino, e a sua posição sobre como
      atribuí-lo.
- [ ] Os limites:
  - [ ] B = VICReg (o resultado é "C vs VICReg", não "C vs SSL em geral");
  - [ ] caveat objetivo × fonte;
  - [ ] L com 2 sementes;
  - [ ] escala pequena (20 000 imagens, 100 épocas);
  - [ ] viés ImageNet do STL-10;
  - [ ] custos de pré-treino estimados.
- [ ] O que os extras acrescentam:
  - [ ] MAE: o professor importa; C-mae não supera B;
  - [ ] patch tokens;
  - [ ] 4 tamanhos.
- [ ] Nenhum número novo: a conclusão só retoma o que está em Resultados e Análise.

## Sugestões de melhoria registradas no projeto

Escolha as que fizerem sentido e justifique cada uma com um resultado:

1. **B com o método do professor (DINO na convnet)**: isola o efeito do objetivo e ataca
   diretamente o caveat da Seç. 2.1. Custo maior e risco de colapso a 96 px (Seç. 1).
2. **Alvos do MAE centrados/padronizados** antes da destilação.
   - Motivo: posto efetivo de 6 / 3,6 das features do MAE, alvos quase colineares para a
     perda de cosseno.
   - ~5 GPU-h por dataset, não executado.
3. **Mais sementes no aluno L** (2 → 3 ou mais), para um desvio confiável.
4. **Mais épocas e dados**: os extras de épocas e a ablação mostram tendência. Há um ponto
   de cruzamento além de 100 épocas e de 20 000 imagens?
5. **Mais tamanhos acima de L** (perto de 10 M, o limite da Seç. 3.9) para procurar o
   cruzamento B > C.
6. **Hiperparâmetros das sondas por encoder** como análise de sensibilidade. É só uma
   verificação: o protocolo principal deve continuar congelado em B-S, como a especificação
   exige. Motivo: as exceções na RBF a 1 % no EuroSAT.
7. **Outro professor da família joint-embedding preditiva (I-JEPA)**, para separar "ViT
   auto-supervisionado" de "DINO".
8. **Cache das vistas do professor** (K vistas pré-geradas, Seç. 3.9), para reduzir o custo
   de C, que hoje é ~73 % forward do professor.
9. **Outras perdas de destilação** (MSE, smooth-L1, ou a distribuição de similaridades do
   SEED), ligando aos trabalhos da Seção 2.
10. **Engenharia**: testes que cubram os dois backends de augmentação. O bug do `no_grad`
    passou pelo smoke test por isso.

## Depois de escrever

Mande a seção. Eu confiro se cada afirmação da conclusão tem respaldo em Resultados e
Análise, se os limites exigidos aparecem e reviso a clareza.
