# Seção 7 — Uso de IA generativa (notas de apoio)

> Material de estudo, não texto do relatório. A redação é sua (regras do curso, node6).
> Fonte completa: `AI_USAGE.md` na raiz do repositório.

## O que o curso exige (node6)

- IA generativa é **permitida no código**, mas deve ser **documentada e citada no
  relatório**, indicando **quais trechos ou etapas** tiveram apoio.
- É **proibida na redação do relatório** (exceto para revisar o texto) e na prova.
- Plágio ou fraude leva a nota zero (node7, node8). Ser exato e completo aqui é o que
  protege você.

## O que declarar (fatos do `AI_USAGE.md`)

**Ferramenta**: Claude Code (Anthropic), modelo Claude Opus 5.5. Cite com
`\citet{anthropic_claudecode}`; confira se essa entrada do `.bib` tem os dados que você
quer.

**Períodos**

| Datas | Etapa |
|---|---|
| 2026-11-05/06 | código inicial |
| 2026-11-09/10 | execução na GPU, correção de bugs e documentação |
| 2026-11-10/11 | experimentos extras |
| 2026-11-28/30 | material de apoio ao relatório: zip do Overleaf, macros de números, checklists e estas notas |

**Código gerado com apoio de IA** (praticamente todo o repositório)

| Arquivo | Conteúdo |
|---|---|
| `data.py` | dados, subconjuntos, augmentação lightly/kornia |
| `models.py` | aluno e professor |
| `train.py` | linhas B e C, custos |
| `extract.py`, `probes.py`, `sanity.py` | features, sondas, diagnósticos, checagem de colapso |
| `throughput.py`, `profile_models.py` | medições |
| `analyze.py`, `plots.py` | tabelas e figuras |
| `config.py`, `utils.py`, `registry.py`, `run_all.sh`, `configs/*.yaml` | infraestrutura |
| `extras.py`, `run_extras.sh`, `compare.py` | extras, CKA, por classe, CPU |
| `latex_tables.py`, `latex_numbers.py`, `report/make_overleaf.sh` | tabelas e macros LaTeX, zip |
| `README.md`, `AI_USAGE.md` | documentação |

**Decisões de design** (dataset, professor, VICReg, arquitetura do aluno, ablação): foram
**propostas pela ferramenta**, seguindo os padrões da especificação. O `AI_USAGE.md` pede
que você as revise, assuma ou altere. Diga no relatório qual foi o caso: se você as
revisou e concordou, diga isso.

**Execuções**: os treinos e as avaliações foram **disparados pela ferramenta** na GPU local.
Os números são gerados pelo código, não escritos pela ferramenta.

**Bugs corrigidos com apoio de IA**: `TrainStream` (`no_grad`) e a leitura de `5e-4` no YAML
(ver `secao4_dificuldades.md`).

**Estimativas com apoio de IA (a conferir por você)**

| Estimativa | Valor | Origem |
|---|---|---|
| Custo do DINO | 3 098 GPU-h (intervalo 2 662–3 098) | Tab. 8 do artigo e README oficial |
| Custo do MAE ViT-B | 2 511 GPU-h | escala do ViT-L pela razão de FLOPs |

Se você conferiu as fontes, diga isso.

**Relatório**

- **Não** foi escrito pela ferramenta.
- O esqueleto (`report/main.tex`) tem só estrutura e comentários.
- As tabelas e as macros de números são geradas por código.
- O `.bib` foi gerado com apoio de IA, com os dados a conferir.
- Se você pedir revisão do texto, declare isso também: é o único uso permitido na
  redação.

## Formato possível

- Uma tabela curta (etapa → apoio de IA sim/não → o que foi feito por você) e uma remissão
  ao `AI_USAGE.md` do repositório para o detalhe.
- **Atualize o `AI_USAGE.md`** com o que **você** fez: revisões, alterações, conferência do
  `.bib` e das estimativas. A tabela "Registro de alterações feitas pelo aluno" existe para
  isso.

## Depois de escrever

Mande a seção. Eu confiro se está completa em relação ao `AI_USAGE.md` (nada omitido) e
reviso a clareza.
