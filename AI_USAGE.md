# Declaração de uso de IA generativa

As regras da disciplina ("Uso de ferramentas de Inteligência Artificial generativa",
página do curso, node6) **permitem** IA generativa na implementação do código, desde que
o uso seja **documentado e citado no relatório**, indicando quais trechos ou etapas
contaram com apoio dessas ferramentas. O uso é **proibido** na prova teórica e na
redação do relatório (exceto para revisar o texto).

## Ferramenta

* Claude Code (Anthropic), modelo Claude Opus 5.5, em 2026-11-05/06 (código inicial),
  2026-11-09/10 (execução na GPU, correções de bugs e documentação) e 2026-11-10/11
  (experimentos extras e material de apoio ao relatório); ver registro abaixo.

## O que foi gerado com apoio de IA

O código inicial deste repositório foi gerado pela ferramenta a partir de
`mo433_project_specification.pdf` e das regras do curso:

| Arquivo | Conteúdo |
|---|---|
| `src/mo433/data.py` | cache dos datasets, subconjunto não rotulado, subconjuntos rotulados, transforms de treino (lightly e kornia/GPU) e de avaliação |
| `src/mo433/models.py` | família de alunos (arquitetura e justificativa) e wrapper do professor |
| `src/mo433/train.py` | treino das linhas B (VICReg) e C (destilação), checkpoint/retomada, registro de custos |
| `src/mo433/extract.py`, `probes.py`, `sanity.py` | extração de features, sondas, diagnósticos, checagens de colapso |
| `src/mo433/throughput.py`, `profile_models.py` | medições de throughput, parâmetros, FLOPs e latência |
| `src/mo433/analyze.py`, `plots.py` | tabelas e figuras |
| `src/mo433/config.py`, `utils.py`, `registry.py`, `run_all.sh`, `configs/*.yaml` | infraestrutura |
| `README.md`, este arquivo | documentação do repositório |
| `src/mo433/extras.py`, `run_extras.sh`, seção `extras:` das configs | experimentos extras: tamanhos XS/M, 25/50 épocas, destilação de patch tokens, professor MAE (2026-11-10) |
| `src/mo433/compare.py` | CKA linear, acurácia por classe, matrizes de confusão, tabela de latência na CPU (2026-11-10) |
| `src/mo433/latex_tables.py`, `report/main.tex`, `report/references.bib` | tabelas LaTeX geradas dos CSVs; esqueleto do relatório **só com estrutura** (capa, seções, figuras e tabelas incluídas, legendas vazias, nenhum texto); dados bibliográficos a conferir (2026-11-10) |

As decisões de design (dataset, professor, VICReg, arquitetura do aluno, ablação de
quantidade de dados) seguem os padrões recomendados pela especificação e foram propostas
pela ferramenta. **Revise-as, assuma-as ou altere-as e registre aqui o que mudou.**

## O que NÃO foi feito com IA

* Os números e as figuras são gerados pelo código, não escritos pela ferramenta. A
  ferramenta disparou as execuções (veja o registro abaixo).
* O relatório, que foi escrito pelo aluno e posteriormente revisado pela ferramenta.

## Registro de alterações feitas pelo aluno

| Data | Arquivo / etapa | Alteração | Com apoio de IA? |
|---|---|---|---|
| 2026-11-09 | ambiente | venv (Python 3.13, torch 2.15.0+cu132) na RTX 5070 Ti Laptop; STL-10 baixado de `cs.stanford.edu` (o `ai.stanford.edu` recusa conexão), md5 conferido | sim (Claude Code) |
| 2026-11-09 | `src/mo433/data.py` (`TrainStream.__iter__`) | **bug corrigido:** o `yield` estava dentro de `with torch.no_grad()`, o que desligava o autograd no passo de treino com `aug_backend: gpu` (erro "element 0 of tensors does not require grad"). As vistas passam a ser geradas sob `no_grad` e entregues fora dele. O smoke test (backend `lightly`) não cobria esse caminho | sim (Claude Code) |
| 2026-11-09 | `src/mo433/config.py`, `sweep.py` | **bug corrigido:** `yaml.safe_load("5e-4")` devolve string (YAML 1.1), o que quebrava `--set train.lr=5e-4` e a varredura. Novo loader que lê notação científica como float; as configs existentes são lidas de forma idêntica | sim (Claude Code) |
| 2026-11-09 | `configs/stl10.yaml` | `teacher.pretrain_gpu_hours: 3098`, estimativa: 800 épocas (`args.txt` oficial do checkpoint) × 0,242 h/época (Tabela 8 de Caron et al., 2021, 2×224²+10×96², 16 GPUs) × 16 GPUs | sim (Claude Code; valor a conferir pelo aluno) |
| 2026-11-09 | `configs/stl10.yaml` (`train.lr`) | 1e-3 → 4e-3, escolhido por `mo433.sweep` (grade 5e-4…8e-3, mesma para B e C; melhor média e ótimo de B) | sim (Claude Code) |
| 2026-11-09 | etapas 1–5 do `run_all.sh` (`make_subsets`, `sanity D`, `throughput`, `sweep`, treinos) | executadas pela ferramenta na GPU local; os números são gerados pelo código | sim (Claude Code) |
| 2026-11-10 | `configs/stl10.yaml`, `README.md` | custo do professor conferido: 800 épocas confirmadas também no artigo (Seç. 4.2); comparação com o README oficial (2,6 dias / 300 ép. / 16 GPUs → 2 662 GPU-h); intervalo 2 662–3 098 documentado, valor 3 098 mantido | sim (Claude Code) |
| 2026-11-10 | experimento EuroSAT (`configs/eurosat.yaml`) | `run_all.sh` completo executado pela ferramenta na GPU local (mesmo lr 4e-3 do STL-10, sem nova varredura) | sim (Claude Code) |
| 2026-11-09 | `README.md`, `CLAUDE.md` | hardware, throughput medido, espelho do STL-10, estado atual | sim (Claude Code) |
| 2026-11-10 | `models.py`, `train.py`, `utils.py`, `config.py`, `profile_models.py`, `analyze.py`, `plots.py` | suporte aos extras: tamanhos extras, `forward_map` do aluno, professor com pooling `avg` e patch tokens, objetivo `cls+patch`, nomes com tag (`ep25`, `patch`, `mae`, `D-mae`), `_replace` na herança de configs, perfil na CPU; o pipeline principal passou a ignorar os treinos extras (as tabelas principais foram regeneradas e são idênticas) | sim (Claude Code) |
| 2026-11-10 | `configs/stl10.yaml` (`extra_teachers.mae.pretrain_gpu_hours: 2511`) | estimativa do custo de pré-treino do MAE ViT-B (1 600 épocas), escalando o tempo do ViT-L pela razão de FLOPs B/L = 0,467; fontes no comentário da config | sim (Claude Code; valor a conferir pelo aluno) |
| 2026-11-10/11 | `run_extras.sh` (STL-10 e EuroSAT) | executado pela ferramenta na GPU local; os números são gerados pelo código | sim (Claude Code) |
| 2026-11-11 | `compare.py`, `extras.py`, `latex_tables.py` | após conferir as saídas: legenda única na figura por classe (o título cobria a legenda), ordem XS/S/M/L nas tabelas de CKA e por classe, e `conclusive` vazio quando a dispersão é zero (professor vs professor a 100 %, antes marcado como conclusivo com gap de −0,0002) | sim (Claude Code) |
| 2026-11-28 | `report/make_overleaf.sh`, `report/main.tex` | script que empacota esqueleto, `.bib`, tabelas e figuras num zip para o Overleaf (reescreve os caminhos das figuras); tabela de perfil ajustada à largura da página | sim (Claude Code) |
| 2026-11-29 | `latex_numbers.py`, `latex_tables.py` (tabela `*_runs`), `report/main.tex` | macros LaTeX geradas dos CSVs para citar números no texto; tabela das execuções individuais; no esqueleto, comentários por seção com o que o curso/especificação exigem, fatos do experimento (com fonte) e dados disponíveis — sem texto do relatório | sim (Claude Code) |
| 2026-11-30 | `report/notas/secao2…8_*.md` | notas de apoio por seção do relatório (exigências do curso e da especificação, fatos e números com fonte, macros disponíveis, perguntas-guia para a análise) — material de estudo, **sem texto do relatório** | sim (Claude Code) |
