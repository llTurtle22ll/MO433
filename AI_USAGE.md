# Declaração de uso de IA generativa

As regras da disciplina ("Uso de ferramentas de Inteligência Artificial generativa",
página do curso, node6) **permitem** IA generativa na implementação do código, desde que
o uso seja **documentado e citado no relatório**, indicando quais trechos ou etapas
contaram com apoio dessas ferramentas. O uso é **proibido** na prova teórica e na
redação do relatório (exceto para revisar o texto).

## Ferramenta

* Claude Code (Anthropic), modelo Claude Opus 5.5, em 2026-11-05.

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

As decisões de design (dataset, professor, VICReg, arquitetura do aluno, ablação de
quantidade de dados) seguem os padrões recomendados pela especificação e foram propostas
pela ferramenta. **Revise-as, assuma-as ou altere-as e registre aqui o que mudou.**

## O que NÃO foi feito com IA

* Os experimentos na GPU, os números e as figuras finais (gerados ao rodar o código).
* O relatório.

## Registro de alterações feitas pelo aluno

| Data | Arquivo / etapa | Alteração | Com apoio de IA? |
|---|---|---|---|
| | | | |
