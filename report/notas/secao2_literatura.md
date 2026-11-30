# Seção 2 — Literatura estudada (notas de apoio)

> Material de estudo, não texto do relatório. Pelas regras do curso (node6), a redação
> é sua; a IA só pode revisar o texto. Confira cada afirmação no artigo original antes
> de usá-la. As chaves `\citet{...}` estão em `report/references.bib`.

## O que a especificação pede (Seç. 1, "Required background")

1. Citar SimCLR, BYOL, DINO, VICReg, I-JEPA e MAE (os métodos), Hinton et al. (KD), SEED,
   CompRess e DisCo (destilação auto-supervisionada) e pelo menos um trabalho de destilação
   ViT→convnet.
2. **Dizer o que esses trabalhos deixam em aberto e como esta comparação trata disso.** É o
   ponto que mais pesa na seção.

## Organização possível (4 blocos)

1. Métodos auto-supervisionados, agrupados nas duas famílias que a própria especificação
   usa: reconstrução (MAE) e joint-embedding (SimCLR, BYOL, DINO, VICReg, I-JEPA).
2. Destilação de conhecimento clássica.
3. Destilação auto-supervisionada para modelos pequenos.
4. Destilação entre arquiteturas, fechando com o que fica em aberto (ligado à pergunta do
   projeto).

## Fichas por trabalho

**Joint-embedding**

- **SimCLR** (`chen2020simclr`): contrastivo (perda NT-Xent) entre duas vistas aumentadas.
  Os negativos vêm do próprio batch, por isso usa batches grandes (até 4096). A
  augmentação forte (crop + cor) é essencial. Treina com uma cabeça de projeção MLP que é
  descartada na avaliação.
  *Ligação:* os projetores de B e C também são descartados. A especificação diz que, com
  batches pequenos, o SimCLR seria o B mais fraco.
- **BYOL** (`grill2020byol`): não usa negativos. Uma rede online com preditor aprende a
  prever uma rede alvo que é média móvel (EMA, τ base 0,996) da online, com
  stop-gradient.
  *Ligação:* a especificação aponta o risco de colapso silencioso e a sensibilidade à EMA
  e à BN. Foi um dos motivos para não usá-lo em B.
- **DINO** (`caron2021dino`): autodestilação sem rótulos. O professor é uma EMA do aluno,
  com a mesma arquitetura. Centering e sharpening evitam o colapso, e usa multi-crop.
  ViT-S/16: 77,0 % de linear probe e 74,5 % de k-NN no ImageNet.
  *Ligação:* é o professor D (`vit_small_patch16_224.dino`). O DINO já é "destilação", mas
  entre modelos iguais e treinados juntos; aqui o professor está congelado e a
  arquitetura muda.
- **VICReg** (`bardes2022vicreg`): termos de variância, invariância e covariância
  (coeficientes 25/25/1), sem negativos, EMA ou stop-grad.
  *Ligação:* é a linha B. O expander do artigo é maior (8192) que o nosso (3×2048). Vale
  mencionar como adaptação ao orçamento.
- **I-JEPA** (`assran2023ijepa`): prediz, no espaço latente, as representações de
  blocos-alvo a partir de um bloco de contexto. Não usa augmentações manuais, e o modelo é
  um ViT.
  *Ligação:* era um professor possível, não usado. A especificação (Seç. 2.1) diz que
  I-JEPA/MAE/MSN não treinam bem uma convnet, então não servem para B.

**Reconstrução**

- **MAE** (`he2022mae`): mascara 75 % dos patches. O encoder é assimétrico (só vê os
  patches visíveis), e um decoder leve reconstrói os pixels. O próprio artigo mostra que o
  linear probe fica bem abaixo do fine-tuning.
  *Ligação:* é o professor extra D-mae. Relacione com o posto efetivo baixo que medimos (6
  no STL-10 e 3,6 no EuroSAT, contra 128 e 81 do DINO) e com a frase da especificação:
  "MAE features are weak under k-NN and linear probes".

**Destilação clássica**

- **Hinton et al.** (`hinton2015distilling`): alvos suaves (softmax com temperatura T) de um
  professor supervisionado, o chamado "dark knowledge". Depende de logits de classe, logo
  de rótulos no treino do professor.
  *Ligação:* aqui não há logits; o alvo é o embedding (token CLS).

**Destilação auto-supervisionada** (verifique nos artigos quais professores e alunos foram
usados)

- **SEED** (`fang2021seed`): o aluno imita a distribuição de similaridades do professor em
  relação a uma fila de embeddings (cross-entropy entre distribuições). Professores:
  ResNets grandes (MoCo-v2/SwAV). Alunos: ResNet-18/34, EfficientNet-B0 e MobileNet-v3.
  Motivação: SSL direto em modelos pequenos rende pouco.
- **CompRess** (`koohpayegani2020compress`): parecido com o SEED; casa as similaridades
  âncora × memory bank entre professor e aluno. Os autores dizem que um AlexNet
  auto-supervisionado comprimido supera o AlexNet supervisionado no ImageNet (confira a
  frase exata).
- **DisCo** (`gao2022disco`): consistência entre os embeddings finais do aluno e do
  professor (MSE), somada ao contrastivo. Aponta um "distilling bottleneck": a dimensão
  oculta do MLP de projeção limita a transferência.
  *Ligação:* a nossa perda 1 − cos é equivalente a MSE entre vetores L2-normalizados
  (‖a−b‖² = 2 − 2cos). O projetor Linear→BN→GELU→Linear(384) dialoga com o gargalo
  apontado.

**ViT→convnet**

- **OFA** (`hao2023ofa`): KD entre arquiteturas heterogêneas (ViT, CNN, MLP), projetando
  features intermediárias para o espaço dos logits. É supervisionado.
- **Cross-Architecture KD** (`liu2022crossarch`): professor transformer, aluno CNN, com
  projetores próprios (cross-attention parcial e projeção linear por grupos). Também é
  supervisionado.
- **DeiT** (`touvron2021deit`, opcional): destilação no sentido inverso (CNN→ViT), com token
  de destilação. Serve para mostrar que o sentido ViT→CNN sem rótulos é menos explorado.

## "O que fica em aberto" (hipóteses: confirme cada uma lendo os artigos)

1. Em SEED, CompRess e DisCo, os professores são **convnets**. Os trabalhos ViT→convnet
   (OFA, Liu et al.) são **supervisionados**. O cruzamento (professor ViT
   auto-supervisionado → aluno convnet, sem rótulos) é menos coberto.
2. **Orçamento igual:** veja se comparam o aluno destilado com o mesmo aluno treinado por
   SSL com as mesmas épocas, passos, batch e otimizador. Procure as épocas da baseline
   MoCo-v2 nos alunos pequenos.
3. **Custo do professor:** veja se algum conta as GPU-horas de pré-treino do professor numa
   medida de "vale a pena".
4. **Regime:** a avaliação costuma ser no ImageNet completo, com 224 px. Aqui são poucos
   dados (20 000 imagens), 96 px e um domínio fora do ImageNet (EuroSAT).
5. **Variância:** veja se reportam a dispersão entre sementes.

Para cada ponto confirmado, "como esta comparação trata disso" aponta para uma parte do
estudo:

| Ponto | Parte do estudo |
|---|---|
| 2 | linha B com o mesmo orçamento (Seç. 3) |
| 3 | `\worth` / tabela de custo |
| 4 | STL-10 + EuroSAT + ablação de dados |
| 5 | sementes × sorteios com o critério de conclusividade |

## Depois de escrever

Mande o parágrafo ou a seção. Eu reviso clareza, correção técnica das afirmações e o uso de
`\citet` (o autor faz parte da frase) versus `\citep` (citação entre parênteses).
