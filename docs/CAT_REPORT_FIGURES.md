# Figuras do Relatorio de Gatos

As figuras geradas localmente para o relatório ficam em [report_assets/cat_report_figures/README.md](/mnt/c/Users/rapha/OneDrive/Desktop/veripet/report_assets/cat_report_figures/README.md:1) depois de rodar `python3 scripts/generate_cat_report_figures.py`.

Pacote previsto:

- `02_training_curves.png`: mostra a convergência do classificador de raça.
- `02_breed_metrics.png`: deixa explícito quais raças ficaram mais frágeis no `02`.
- `02_confusion_matrix.png`: matriz completa para a seção quantitativa.
- `02_top_confusions.png`: resume as trocas mais frequentes.
- `02_error_mosaic.png`: análise qualitativa de erros reais.
- `03_summary_metrics.png`: comparação consolidada do sweep do `03`.
- `03_learning_curves.png`: painel com as curvas de validação e perda de treino de todos os runs recuperados do `03`.
- `04_summary_metrics.png`: comparação final entre `ConvNeXt-Small + ArcFace` e `ConvNeXt-Small + TripletMarginLoss`.
- `04_learning_curves_missing.png`: registra a lacuna dos históricos por época do `04`.
- `04_verification_grade_drive.png`: artefato visual original do `04` recuperado diretamente do Drive.

Leitura recomendada no texto:

- No `02`, o padrão mais forte é a confusão de várias raças conhecidas com `breed_unknown`, especialmente `Bengal`, `British Shorthair`, `Maine Coon` e `Ragdoll`.
- No `03`, `ConvNeXt-Small + TripletMarginLoss` lidera no sweep consolidado em `test_auc`.
- No `04`, o follow-up em amostra cheia inverte a liderança e coloca `ArcFace` à frente de `Triplet` em `val_auc`, `test_auc` e `test_accuracy`.
- As curvas por época do `04` não apareceram entre os artefatos persistidos recuperados do Drive em `2026-05-10`; para incluir esse painel no relatório final, será preciso reexportar `training_history.csv` ou `training_curves.png` de cada run.
