# Cat Breed Classification Optuna Search

Busca opcional de hiperparametros para o fluxo felino de classificacao de racas.
Ela nao altera o notebook `02_classification_workflow.ipynb` nem o baseline
`run_classification_workflow`; use apenas quando quiser explorar uma curva melhor
de treino/validacao para o ConvNeXt-S atual.

## Colab

Use o notebook dedicado:

```text
notebooks/colab/02b_classification_optuna_workflow.ipynb
```

Instale o Optuna no runtime:

```python
!pip install -q optuna
```

Cheque o espaco de busca sem carregar dados nem treinar:

```python
from pathlib import Path
from pprint import pprint

from veripet.research.optuna_classification import (
    ClassificationOptunaConfig,
    run_optuna_classification_search,
)

DRIVE_VERIPET_ROOT = Path("/content/drive/MyDrive/veripet")

dry = run_optuna_classification_search(
    ClassificationOptunaConfig(
        project_root=REPO_DIR,
        drive_root=DRIVE_VERIPET_ROOT,
        experiment_fraction=1.0,
        dry_run=True,
    )
)
pprint(dry["search_space"])
```

Rode um teste de fumaca antes da busca real:

```python
smoke = run_optuna_classification_search(
    ClassificationOptunaConfig(
        project_root=REPO_DIR,
        drive_root=DRIVE_VERIPET_ROOT,
        experiment_fraction=0.05,
        n_trials=1,
        epochs=1,
        smoke=True,
        cache_images=False,
    )
)
pprint(smoke)
```

Busca recomendada inicial para A100:

```python
summary = run_optuna_classification_search(
    ClassificationOptunaConfig(
        project_root=REPO_DIR,
        drive_root=DRIVE_VERIPET_ROOT,
        backbone_name="convnext_small.fb_in22k_ft_in1k",
        experiment_fraction=1.0,
        n_trials=20,
        epochs=8,
        early_stopping_patience=3,
        use_amp=True,
        num_workers=0,
        cache_images=False,
        study_name="cat_convnext_small_classification_optuna",
    )
)
pprint(summary["best_params"])
```

Os artefatos ficam em:

```text
drive/MyDrive/veripet/cats/classification/results/optuna_convnext_small_fb_in22k_ft_in1k/
```

Arquivos principais:

- `optuna_dry_run.json`: espaco de busca e configuracao, sem treino.
- `trial_###_history.csv`: curva por trial, quando `save_trial_histories=True`.
- `optuna_trials.csv`: tabela consolidada dos trials.
- `optuna_best_params.json`: melhor validacao e melhores hiperparametros.

## Espaco De Busca

- `learning_rate`: `3e-5` a `5e-4`, escala log.
- `weight_decay`: `1e-6` a `5e-3`, escala log.
- `label_smoothing`: `0.0` a `0.15`.
- `dropout`: `0.0` a `0.3`, inserido antes da cabeca classificadora.
- `stochastic_depth`: `0.0` a `0.2`, aplicado aos blocos que suportam `StochasticDepth`.
- `batch_size`: `32`, `48`, `64` ou `96`.
- augmentations leves: crop scale, color jitter, rotacao e random erasing.
- `scheduler`: cosine ou ReduceLROnPlateau.
- `freeze_policy`: treino completo desde o inicio ou 1-2 epocas iniciais so na cabeca.

Depois da busca, rode um treino final mais longo com os melhores parametros em
uma celula separada ou adapte uma chamada nova mantendo o baseline original
como referencia de comparacao.


Se o runtime do Colab matar os workers do `DataLoader`, reduza `NUM_WORKERS` para `0` e tente novamente. Isso e o ajuste mais efetivo para evitar `worker exited unexpectedly` em trials repetidos.
