# VeriPet Cat

Recorte publico do fluxo felino do VeriPet para uso em Colab.

Este repositorio contem apenas o necessario para os experimentos de gatos:

- classificacao de racas felinas;
- verificacao por identidade em PetFace Cats;
- preparacao local de manifests/splits;
- busca Optuna opcional para melhorar o classificador de racas;
- taxonomia felina e testes leves do nucleo de pesquisa.

## Colab

Use os notebooks em `notebooks/colab/`. Eles ja clonam este repositorio:

```python
REPO_SLUG = "mdrapha/veripet-cat"
REPO_DIR = Path("/content/veripet-cat")
```

Notebook principal para a classificacao de racas:

```text
notebooks/colab/02_classification_workflow.ipynb
```

Para a busca Optuna, veja:

```text
docs/CAT_CLASSIFICATION_OPTUNA.md
```

## Estrutura

```text
src/veripet/research/          # codigo reutilizavel dos fluxos felinos
notebooks/colab/               # notebooks Colab ativos de gatos
scripts/                       # preparacao local e figuras do relatorio felino
references/cat_breed_taxonomy/ # aliases e decisoes de taxonomia felina
docs/                          # notas de uso e figuras de gatos
tests/research/                # testes leves do nucleo
```

## Instalar Localmente

```bash
python3 -m pip install -e .
python3 -m pip install -r requirements.txt
```

Optuna e opcional; instale apenas para a busca de hiperparametros:

```bash
python3 -m pip install optuna
```

## Testes Leves

```bash
PYTHONPATH=src python3 -m pytest tests/research -q
```

Os treinos completos devem ser executados no Colab/GPU; este repo nao inclui
os datasets brutos nem checkpoints treinados.
