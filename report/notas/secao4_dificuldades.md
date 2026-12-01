# Seção 4 — Dificuldades e soluções propostas (notas de apoio)

> Material de estudo, não texto do relatório. A redação é sua (regras do curso, node6).
> Fontes: `AI_USAGE.md` (registro de alterações), histórico do git e logs em `results/`.

## O que o curso exige

- A página de regras (node5) lista "dificuldades" e "soluções propostas" como partes do
  relatório.
- A especificação não pede nada específico aqui. Mas a Seç. 8 diz que "honest analysis of
  a negative result is a good report", e a correção e justiça da comparação pesam mais
  que a acurácia.

## Como organizar

Para cada item, a mesma estrutura: **problema → como foi percebido → solução → efeito**.
Escolha 4–6 itens relevantes; não precisa listar todos. Separe dificuldades de
**engenharia** (bugs, desempenho) das **metodológicas** (custo do professor, split do
EuroSAT, MAE).

**Atenção (honestidade e regra do node6):** vários desses problemas foram diagnosticados e
corrigidos com apoio do Claude Code (está no `AI_USAGE.md`). Ao descrevê-los, deixe claro
quem fez o quê, ou remeta à seção de uso de IA.

## Itens registrados

### Engenharia

1. **Espelho do STL-10 fora do ar**
   - Problema: `ai.stanford.edu` recusava conexão.
   - Solução: dataset baixado de `cs.stanford.edu`, com o md5 conferido.
   - Efeito: nenhum nos resultados. É um item menor; inclua só se quiser.
2. **Carregador de dados como gargalo**
   - Percebido no throughput: augmentação na CPU (lightly) a
     `\fact{stl10}{thr_loader_lightly}` img/s (≈ 3 540), praticamente igual ao passo de
     B-S (`\fact{stl10}{thr_step_B_S}`, ≈ 3 280). Com a augmentação, a CPU passaria a
     limitar o treino.
   - Solução: augmentação reimplementada na GPU (kornia), com os mesmos parâmetros do
     `VICRegViewTransform`, chegando a `\fact{stl10}{thr_loader_gpu}` img/s (≈ 12 270, 3,5×).
   - É exatamente o caso previsto na Seç. 3.9 ("move augmentation to the GPU").
   - Vale dizer como você garantiu que os parâmetros são os mesmos do lightly (ver
     `src/mo433/data.py`).
3. **Bug: `yield` dentro de `torch.no_grad()`** (`TrainStream.__iter__`, `data.py`)
   - Problema: o gerador de vistas na GPU entregava os lotes ainda dentro do contexto
     `no_grad`, o que desligava o autograd no passo de treino.
   - Percebido pelo erro "element 0 of tensors does not require grad" ao rodar com
     `aug_backend: gpu`. O smoke test usava o backend `lightly` (CPU) e não cobria esse
     caminho.
   - Solução: gerar as vistas sob `no_grad` e entregá-las fora dele.
   - Lição para as sugestões: testes devem cobrir os dois backends.
4. **Bug: YAML 1.1 lia `5e-4` como string** (`config.py`)
   - Problema: `yaml.safe_load("5e-4")` devolve `str`, o que quebrava
     `--set train.lr=5e-4` e a varredura.
   - Solução: um loader que lê notação científica como float. As configs existentes são
     lidas da mesma forma.
5. **Taxa de aprendizado inicial**
   - O padrão inicial era 1e-3 (o "around 10⁻³" da Seç. 3.4).
   - Uma varredura com a mesma grade para B e C (5e-4 … 8e-3, 20 épocas) levou a 4e-3:
     melhor média e ótimo de B.
   - O ótimo de C seria 8e-3. A escolha não favorece C (ver notas da Seç. 3).

### Metodológicas

6. **Custo de pré-treino do professor não publicado como número único**
   - O DINO não publica as GPU-horas do ViT-S/16 de 800 épocas.
   - Estimativa por duas fontes:
     - Tabela 8 do artigo (0,242 h/época × 800 ép. × 16 GPUs = 3 098 GPU-h);
     - README oficial (2,6 dias, 300 ép., 16 GPUs, extrapolado = 2 662 GPU-h).
   - Usou-se 3 098, com o intervalo 2 662–3 098 documentado. No relatório, trate como
     estimativa. Uma diferença de ~15 % não muda a ordem de grandeza da conclusão de
     custo; confira isso nos números do `\worth`.
7. **Custo do MAE ViT-B também não publicado**
   - Estimado a partir do ViT-L (1 600 épocas) pela razão de FLOPs B/L = 0,467:
     `\fact{stl10}{mae_pretrain_gpuh}` GPU-h (2 511).
   - Fontes no comentário de `configs/stl10.yaml`. Também é uma estimativa.
8. **MAE com features de posto efetivo muito baixo**
   - Posto efetivo: `\diag{stl10}{D-mae}{erank}` (6,0) no STL-10 e
     `\diag{eurosat}{D-mae}{erank}` (3,6) no EuroSAT, contra `\diag{stl10}{D}{erank}`
     (128) e `\diag{eurosat}{D}{erank}` (81) do DINO.
   - A destilação do MAE usou a mesma perda 1 − cos, sem centrar ou padronizar os alvos.
     O cosseno com alvos quase colineares dá pouco sinal (é uma hipótese a discutir, não
     testada).
   - Proposta não executada: centrar/padronizar os alvos do MAE (~5 GPU-h por dataset).
     Pode ir para as sugestões.
9. **EuroSAT sem split não rotulado separado**
   - Solução: divisão estratificada 80/20 fixa. O conjunto não rotulado sai do treino, logo
     as imagens das sondas estão nele (sem rótulos).
   - A Seç. 4.2 diz que isso é prática padrão e não é vazamento, mas que deve ser
     declarado.
10. **Aluno L com só 2 sementes**
    - Imposto pelo custo e permitido pela especificação, mas o desvio com n = 2 sementes é
      pouco confiável.
    - Solução: mostrar as execuções individuais (`tables/<ds>_runs`) e ser mais cauteloso
      ao chamar um gap de conclusivo (Seç. 2).

## Depois de escrever

Mande a seção. Eu confiro se a descrição técnica de cada bug está correta e reviso a
clareza.
