#!/usr/bin/env python3
"""Generate report figures for cat experiments 02, 03, and 04.

This script rebuilds the main charts for the cat report from the persisted
Drive artifacts that were manually recovered into the constants below.
It also creates a small qualitative panel for classification errors using the
locally synced cat images.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report_assets" / "cat_report_figures"
IMAGE_ROOT = ROOT / "drive" / "MyDrive" / "veripet" / "cats" / "classification" / "images"
FULL_SAMPLE_PREDICTIONS = OUT_DIR / "02_sample_predictions_full.csv"
EXP02_TRAINING_HISTORY = OUT_DIR / "02_training_history.csv"
EXP02_CLASSIFICATION_REPORT = OUT_DIR / "02_classification_report.csv"
EXP02_CONFUSION_MATRIX = OUT_DIR / "02_confusion_matrix.csv"
EXP02_SUMMARY = OUT_DIR / "02_summary.json"

COLORS = {
    "blue": "#355C9A",
    "light_blue": "#6E8FC7",
    "green": "#4C956C",
    "orange": "#D17B0F",
    "red": "#B24A4A",
    "gold": "#D5A021",
    "rose": "#C96C74",
    "ink": "#333333",
    "gray": "#67707A",
    "grid": "#BFC5CE",
    "white": "#FFFFFF",
}

EXP03_LEADERBOARD_CSV = """experiment_name,backbone,head,loss,seed,threshold,val_auc,val_accuracy,test_auc,test_accuracy,test_f1,test_eer,tar_at_far_1pct,tar_at_far_0_1pct,negative_same_breed_accuracy,negative_diff_breed_accuracy,positive_accuracy
convnext_small_fb_in22k_ft_in1k__embeddingonly__tripletmarginloss__seed42__sample_10pct_identity_capped_mixed,convnext_small.fb_in22k_ft_in1k,EmbeddingOnly,TripletMarginLoss,42,0.42417794466018677,0.9565154503616042,0.9025641025641026,0.9589158239143367,0.8902439024390244,0.8928571428571429,0.1097560975609756,0.5975609756097561,0.3231707317073171,0.8170731707317073,0.9146341463414634,0.9146341463414634
convnext_small_fb_in22k_ft_in1k__arcface__arcface__seed42__sample_10pct_identity_capped_mixed,convnext_small.fb_in22k_ft_in1k,ArcFace,ArcFace,42,0.3007131814956665,0.95379355687048,0.8897435897435897,0.936570493753718,0.8689024390243902,0.873156342182891,0.13414634146341464,0.4573170731707317,0.23780487804878048,0.7317073170731707,0.9390243902439024,0.9024390243902439
resnet101_a1_in1k__embeddingonly__tripletmarginloss__seed42__sample_10pct_identity_capped_mixed,resnet101.a1_in1k,EmbeddingOnly,TripletMarginLoss,42,0.19147586822509766,0.9403747534516765,0.8730769230769231,0.9287626412849495,0.8414634146341463,0.8414634146341463,0.1585365853658537,0.5182926829268293,0.3597560975609756,0.7926829268292683,0.8902439024390244,0.8414634146341463
efficientnet_b3_ra2_in1k__arcface__arcface__seed42__sample_10pct_identity_capped_mixed,efficientnet_b3.ra2_in1k,ArcFace,ArcFace,42,0.20132142305374146,0.9284286653517423,0.8551282051282051,0.9126264128494943,0.8201219512195121,0.8206686930091185,0.17682926829268295,0.5914634146341463,0.5121951219512195,0.7439024390243902,0.8902439024390244,0.823170731707317
efficientnet_b3_ra2_in1k__embeddingonly__tripletmarginloss__seed42__sample_10pct_identity_capped_mixed,efficientnet_b3.ra2_in1k,EmbeddingOnly,TripletMarginLoss,42,0.15438279509544373,0.9222879684418146,0.8474358974358974,0.9107302201070792,0.8170731707317073,0.8170731707317073,0.1829268292682927,0.5426829268292683,0.5365853658536586,0.7682926829268293,0.8658536585365854,0.8170731707317073
resnet101_a1_in1k__arcface__arcface__seed42__sample_10pct_identity_capped_mixed,resnet101.a1_in1k,ArcFace,ArcFace,42,0.12866419553756714,0.9315581854043392,0.8743589743589744,0.9096891731112433,0.8262195121951219,0.8267477203647416,0.17682926829268295,0.4634146341463415,0.3902439024390244,0.7439024390243902,0.9024390243902439,0.8292682926829268
"""

EXP04_LEADERBOARD_CSV = """experiment_name,backbone,head,loss,seed,threshold,val_auc,val_accuracy,test_auc,test_accuracy,test_f1,test_eer,tar_at_far_1pct,tar_at_far_0_1pct,negative_same_breed_accuracy,negative_diff_breed_accuracy,positive_accuracy
convnext_small_fb_in22k_ft_in1k__arcface__arcface__seed42__sample_10pct_identity_capped_mixed,convnext_small.fb_in22k_ft_in1k,ArcFace,ArcFace,42,0.27964264154434204,0.9776134122287968,0.926923076923077,0.9721891731112433,0.9115853658536586,0.9113149847094801,0.09146341463414633,0.7134146341463414,0.6951219512195121,0.8658536585365854,0.9634146341463414,0.9085365853658537
convnext_small_fb_in22k_ft_in1k__embeddingonly__tripletmarginloss__seed42__sample_10pct_identity_capped_mixed,convnext_small.fb_in22k_ft_in1k,EmbeddingOnly,TripletMarginLoss,42,0.4909762442111969,0.9483892176199868,0.8858974358974359,0.948430993456276,0.8780487804878049,0.8802395209580838,0.12804878048780488,0.6402439024390244,0.24390243902439024,0.7926829268292683,0.926829268292683,0.8963414634146342
"""

EXP03_HISTORIES = {
    "ConvNeXt-S Triplet": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,0.2370787661883139,0.0,0.9328731097961868,0.8730769230769231,0.41532641649246216
2,0.16402245000485452,0.0,0.9365220249835634,0.8653846153846154,0.3716508746147156
3,0.184983727912749,0.0,0.9382577251808021,0.8743589743589744,0.437156081199646
4,0.15782224867613084,0.0,0.9410124917817225,0.8743589743589744,0.45404112339019775
5,0.16800281345363585,0.0,0.942853385930309,0.8846153846153846,0.3863118290901184
6,0.14257080444405157,0.0,0.9480407626561472,0.8923076923076924,0.3952126204967499
7,0.1321076744145924,0.0,0.9520578566732413,0.8987179487179487,0.43364274501800537
8,0.1322884922546725,0.0,0.9565088757396449,0.8961538461538462,0.4233464002609253
9,0.13571475342577022,0.0,0.954017094017094,0.9038461538461539,0.41711047291755676
10,0.13287521309910283,0.0,0.9543852728468113,0.8961538461538462,0.4163637161254883
11,0.09424740520696487,0.0,0.9545496383957922,0.8987179487179487,0.3831816017627716
12,0.11626129549357199,0.0,0.9546482577251808,0.8987179487179487,0.411807656288147
13,0.10793682187795639,0.0,0.9556804733727811,0.9,0.43306201696395874
14,0.101068698110119,0.0,0.9564760026298488,0.9,0.4175501763820648
15,0.102644442430427,0.0,0.9565154503616042,0.9025641025641026,0.42417794466018677
""",
    "ConvNeXt-S ArcFace": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,21.189869665330455,0.0,0.9061867192636424,0.8320512820512821,0.45061323046684265
2,19.74192976182507,0.0,0.9232281393819856,0.8551282051282051,0.47886720299720764
3,18.365247664913053,0.0,0.9339842209072978,0.8705128205128205,0.4253308176994324
4,17.082616621448146,0.0,0.9353057199211046,0.8782051282051282,0.3558860123157501
5,15.946055073891916,0.0,0.9426955950032873,0.8807692307692307,0.31633371114730835
6,14.866587423509166,0.0,0.946370808678501,0.882051282051282,0.33309853076934814
7,13.918089712819745,0.0010080645161290322,0.9480210387902696,0.8833333333333333,0.2719117999076843
8,13.155807495117188,0.0010080645161290322,0.9522419460881,0.8858974358974359,0.23671403527259827
9,12.387235918352681,0.0030241935483870967,0.95379355687048,0.8897435897435897,0.3007131814956665
10,11.812850644511562,0.007056451612903226,0.9511571334648258,0.8871794871794871,0.26985645294189453
11,11.386242804988738,0.014112903225806451,0.9511111111111111,0.8858974358974359,0.32082730531692505
12,11.06944102625693,0.01965725806451613,0.953655489809336,0.8910256410256411,0.300790399312973
13,10.914077851080126,0.021169354838709676,0.9533333333333334,0.8897435897435897,0.26441651582717896
14,10.70913948551301,0.023689516129032258,0.9531886916502301,0.8884615384615384,0.29638299345970154
15,10.557138043065224,0.023689516129032258,0.9534648257725181,0.8910256410256411,0.3000955879688263
""",
    "ResNet101 Triplet": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,0.21095727768636519,0.0,0.8918639053254438,0.8141025641025641,0.12782885134220123
2,0.22199628237755067,0.0,0.8865154503616042,0.8217948717948718,0.11475738883018494
3,0.2076851151162578,0.0,0.9104602235371466,0.8397435897435898,0.14034169912338257
4,0.18792584923005873,0.0,0.9165351742274819,0.8487179487179487,0.13438424468040466
5,0.148708876582884,0.0,0.9272649572649573,0.8551282051282051,0.17346930503845215
6,0.1724979906312881,0.0,0.932879684418146,0.8641025641025641,0.17629970610141754
7,0.18151844389015628,0.0,0.9360420775805391,0.8628205128205129,0.18027114868164062
8,0.1656765868106196,0.0,0.9379487179487179,0.8666666666666667,0.20156535506248474
9,0.1326303944712685,0.0,0.9345299145299145,0.8756410256410256,0.16668979823589325
10,0.15955623575756628,0.0,0.9403747534516765,0.8730769230769231,0.19147586822509766
11,0.13885942431947879,0.0,0.940164365548981,0.8730769230769231,0.1905643790960312
12,0.14795731224360004,0.0,0.9384418145956608,0.8717948717948718,0.18063481152057648
13,0.12221039939791925,0.0,0.9349112426035503,0.8705128205128205,0.17913761734962463
14,0.1243367884908953,0.0,0.9387442472057856,0.8717948717948718,0.18708845973014832
15,0.12173280768817471,0.0,0.9389875082182775,0.8692307692307693,0.17238593101501465
""",
    "ResNet101 ArcFace": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,21.19609623570596,0.0,0.8623142669296515,0.7923076923076923,0.10054874420166016
2,19.222543224211663,0.0,0.8954963839579224,0.8243589743589743,0.18430954217910767
3,17.514594724101404,0.0,0.9170216962524654,0.8602564102564103,0.17958036065101624
4,15.784618685322423,0.0,0.9207363576594346,0.8551282051282051,0.181751549243927
5,14.08932448971656,0.0005040322580645161,0.9272386587771203,0.8615384615384616,0.1470373272895813
6,12.488486289978027,0.007056451612903226,0.9278632478632478,0.8615384615384616,0.16798800230026245
7,11.000609151778683,0.029233870967741934,0.9296055226824458,0.8615384615384616,0.16325467824935913
8,9.693317105693202,0.06401209677419355,0.9296186719263643,0.8615384615384616,0.11507171392440796
9,8.570455320419804,0.10987903225806452,0.9310979618671926,0.867948717948718,0.11537367105484009
10,7.629609261789629,0.1592741935483871,0.9308744247205786,0.8717948717948718,0.11477513611316681
11,6.98569211652202,0.19808467741935484,0.9315581854043392,0.8743589743589744,0.12866419553756714
12,6.473639811238935,0.2247983870967742,0.9289546351084813,0.8705128205128205,0.12720142304897308
13,6.0818253178750314,0.2550403225806452,0.930138067061144,0.8730769230769231,0.1148345097899437
14,5.884622758434665,0.26713709677419356,0.9295529257067718,0.8743589743589744,0.1091153472661972
15,5.769017680998771,0.2782258064516129,0.9298685075608153,0.8756410256410256,0.11450828611850739
""",
    "EffNet-B3 ArcFace": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,21.413780027820216,0.0,0.8633596318211703,0.7897435897435897,0.1349639892578125
2,20.63562374730264,0.0,0.8723602892833662,0.8051282051282052,0.11465393751859665
3,19.836657185708322,0.0,0.8908152531229454,0.8141025641025641,0.18364006280899048
4,19.0659604841663,0.0,0.8991452991452992,0.8256410256410256,0.20405054092407227
5,18.406671647102602,0.0,0.9087179487179488,0.8307692307692308,0.20027188956737518
6,17.861104903682584,0.0,0.9166929651545036,0.841025641025641,0.19145534932613373
7,17.18802895084504,0.0,0.9199211045364891,0.8435897435897436,0.23769249022006989
8,16.75926294634419,0.0,0.9253320184089415,0.85,0.19423657655715942
9,16.332866884046986,0.0,0.924266929651545,0.8474358974358974,0.1774008721113205
10,16.008838530509703,0.0,0.9266600920447075,0.85,0.18401102721691132
11,15.777903064604729,0.0,0.9259368836291914,0.8512820512820513,0.20449072122573853
12,15.543237870739352,0.0,0.9272386587771203,0.8525641025641025,0.19859793782234192
13,15.435942342204433,0.0,0.9274819197896121,0.8525641025641025,0.21232101321220398
14,15.374251611771122,0.0,0.9284286653517423,0.8551282051282051,0.20132142305374146
15,15.316154479980469,0.0,0.927784352399737,0.8512820512820513,0.19220353662967682
""",
    "EffNet-B3 Triplet": """epoch,train_loss,train_accuracy,val_auc,val_accuracy,val_threshold
1,0.2535957626758083,0.0,0.8717094017094017,0.7961538461538461,0.09617297351360321
2,0.24315834478024514,0.0,0.8817357001972387,0.8064102564102564,0.13578051328659058
3,0.2271910761633227,0.0,0.8896318211702827,0.8217948717948718,0.13679401576519012
4,0.21346651354143698,0.0,0.8982117028270874,0.8294871794871795,0.11664347350597382
5,0.22866904254882567,0.0,0.9038593030900723,0.8282051282051283,0.15783430635929108
6,0.20877806121303188,0.0,0.9061275476660092,0.8307692307692308,0.15130175650119781
7,0.21851573884487152,0.0,0.9107363576594346,0.8384615384615385,0.15395501255989075
8,0.19741219714764627,0.0,0.9135108481262327,0.841025641025641,0.1570487916469574
9,0.22991293620678685,0.0,0.9173109796186719,0.8487179487179487,0.1533796191215515
10,0.22066463289722318,0.0,0.9181196581196581,0.8512820512820513,0.16070795059204102
11,0.1942709924713258,0.0,0.9190401051939513,0.8423076923076923,0.1691681146621704
12,0.1991896451480927,0.0,0.9200525969756739,0.85,0.14668215811252594
13,0.20620891259562585,0.0,0.9198750821827745,0.8448717948717949,0.1619257926940918
14,0.21290176277679781,0.0,0.920387902695595,0.8448717948717949,0.17374366521835327
15,0.23218503017579356,0.0,0.9222879684418146,0.8474358974358974,0.15438279509544373
""",
}


def _df(csv_text: str, *, index_col: int | str | None = None) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(csv_text.strip()), index_col=index_col)


def _ensure_out() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def _configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.facecolor": COLORS["white"],
            "savefig.facecolor": COLORS["white"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _setup_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=COLORS["grid"], lw=0.7, alpha=0.45)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=320, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _clean_label(value: str) -> str:
    return " ".join(str(value).replace("_", " ").split())


def _load_exp02_history() -> pd.DataFrame:
    return pd.read_csv(EXP02_TRAINING_HISTORY)


def _load_exp02_report() -> pd.DataFrame:
    return pd.read_csv(EXP02_CLASSIFICATION_REPORT)


def _load_exp02_confusion() -> pd.DataFrame:
    return pd.read_csv(EXP02_CONFUSION_MATRIX, index_col=0)


def _load_exp02_samples() -> pd.DataFrame:
    return pd.read_csv(FULL_SAMPLE_PREDICTIONS)


def _short_label(row: pd.Series) -> str:
    backbone = {
        "convnext_small.fb_in22k_ft_in1k": "ConvNeXt-S",
        "resnet101.a1_in1k": "ResNet101",
        "efficientnet_b3.ra2_in1k": "EffNet-B3",
    }.get(row["backbone"], row["backbone"])
    loss = row["loss"].replace("TripletMarginLoss", "Triplet").replace("ArcFace", "ArcFace")
    return f"{backbone}\n{loss}"


def plot_exp02_training_curves() -> None:
    history = _load_exp02_history()
    best_epoch = int(history.loc[history["val_accuracy"].idxmax(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    axes[0].plot(history["epoch"], history["train_loss"], color=COLORS["blue"], lw=2.0, label="Treino")
    axes[0].plot(history["epoch"], history["val_loss"], color=COLORS["orange"], lw=2.0, label="Validação")
    axes[0].axvline(best_epoch, color=COLORS["red"], lw=1.3, ls="--", label="Melhor época")
    axes[0].set_title("(a) Perda")
    axes[0].set_ylabel("Perda")

    axes[1].plot(history["epoch"], history["train_accuracy"] * 100, color=COLORS["blue"], lw=2.0, label="Treino")
    axes[1].plot(history["epoch"], history["val_accuracy"] * 100, color=COLORS["orange"], lw=2.0, label="Validação")
    axes[1].axvline(best_epoch, color=COLORS["red"], lw=1.3, ls="--", label="Melhor época")
    axes[1].set_title("(b) Acurácia")
    axes[1].set_ylabel("Acurácia (%)")

    for ax in axes:
        ax.set_xlabel("Época")
        _setup_axis(ax)
        ax.legend(frameon=False, fontsize=8.8)
    _save(fig, "02_training_curves.png")


def plot_exp02_breed_metrics() -> None:
    report = _load_exp02_report()
    report = report.sort_values("recall")
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(report))
    ax.barh(y - 0.18, report["recall"] * 100, height=0.34, color=COLORS["blue"], label="Recall")
    ax.barh(y + 0.18, report["f1_score"] * 100, height=0.34, color=COLORS["green"], label="F1")
    ax.set_yticks(y)
    ax.set_yticklabels([_clean_label(breed) for breed in report["breed"]])
    lower_bound = max(0, np.floor(report["recall"].min() * 100 / 10) * 10 - 10)
    ax.set_xlim(lower_bound, 101)
    ax.set_xlabel("Valor (%)")
    ax.set_ylabel("Raça")
    _setup_axis(ax, grid_axis="x")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    _save(fig, "02_breed_metrics.png")


def plot_exp02_confusion_matrix() -> None:
    matrix = _load_exp02_confusion()
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels([_clean_label(col) for col in matrix.columns], rotation=45, ha="right")
    ax.set_yticklabels([_clean_label(idx) for idx in matrix.index])
    ax.set_title("Matriz de confusão do experimento 02")
    ax.set_xlabel("Predição")
    ax.set_ylabel("Classe real")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            color = "white" if value > matrix.values.max() * 0.45 else COLORS["ink"]
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "02_confusion_matrix.png")


def plot_exp02_top_confusions() -> None:
    matrix = _load_exp02_confusion()
    rows: list[dict[str, object]] = []
    for true_label in matrix.index:
        for pred_label in matrix.columns:
            if true_label == pred_label:
                continue
            count = int(matrix.loc[true_label, pred_label])
            if count > 0:
                rows.append({"transition": f"{_clean_label(true_label)} → {_clean_label(pred_label)}", "count": count})
    frame = pd.DataFrame(rows).sort_values("count", ascending=False).head(8)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(frame["transition"][::-1], frame["count"][::-1], color=COLORS["green"], alpha=0.9)
    ax.set_xlabel("Número de casos")
    ax.set_ylabel("Transição de erro")
    _setup_axis(ax, grid_axis="x")
    _save(fig, "02_top_confusions.png")


def plot_exp02_error_mosaic() -> None:
    samples_df = _load_exp02_samples()
    samples_df = samples_df[samples_df["true_breed"] != samples_df["pred_breed"]].copy()
    samples_df = samples_df.sort_values(["true_breed", "pred_breed", "pred_confidence"], ascending=[True, True, False])
    selected: list[dict[str, object]] = []
    for _, sub in samples_df.groupby(["true_breed", "pred_breed"], sort=False):
        selected.extend(sub.head(1).to_dict("records"))
    samples = selected[:8]

    total = max(1, len(samples))
    cols = min(4, total)
    rows = int(np.ceil(total / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 4.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, sample in zip(axes, samples):
        path = IMAGE_ROOT / sample["filename"]
        if path.exists():
            image = Image.open(path).convert("RGB")
            ax.imshow(image)
        ax.text(
            0.02,
            -0.09,
            f"Classe real: {_clean_label(sample['true_breed'])}\nPredição: {_clean_label(sample['pred_breed'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color=COLORS["gray"],
        )
        ax.set_title(
            f"({_clean_label(sample['true_breed'])} → {_clean_label(sample['pred_breed'])})",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
            spine.set_edgecolor("#D5DCE5")
    for ax in axes[len(samples):]:
        ax.axis("off")
    if len(samples) == 0:
        axes[0].axis("off")
        axes[0].text(
            0.02,
            0.95,
            "Não houve erros entre raças conhecidas\nno artefato de predições disponível.",
            transform=axes[0].transAxes,
            ha="left",
            va="top",
            fontsize=12,
            color=COLORS["ink"],
        )
    fig.suptitle(
        "Análise qualitativa dos erros entre raças conhecidas",
        fontsize=13,
        color=COLORS["ink"],
        fontweight="bold",
    )
    _save(fig, "02_error_mosaic.png")


def plot_exp02_unknown_mosaic() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.axis("off")
    ax.text(
        0.02,
        0.95,
        "\n".join(
            [
                "Classe Raça Desconhecida não se aplica à versão corrigida do Exp 02.",
                "",
                "O manifesto atualizado preserva as 19 raças originais do CatBreedsRefined-v2",
                "e remove o agrupamento artificial em `breed_unknown`.",
                "",
                "Consequência para o relatório:",
                "a análise qualitativa deve focar apenas em confusões entre raças conhecidas.",
            ]
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        color=COLORS["ink"],
    )
    _save(fig, "02_unknown_mosaic.png")


def plot_exp03_summary() -> None:
    frame = _df(EXP03_LEADERBOARD_CSV)
    frame["label"] = frame.apply(_short_label, axis=1)
    frame = frame.sort_values("test_auc", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    y = np.arange(len(frame))
    height = 0.34

    axes[0].barh(y - height / 2, frame["val_auc"] * 100, height=height, color=COLORS["blue"], alpha=0.9, label="Validação")
    axes[0].barh(y + height / 2, frame["test_auc"] * 100, height=height, color=COLORS["green"], alpha=0.9, label="Teste")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(frame["label"])
    axes[0].set_xlim(88, 97)
    axes[0].set_title("(a) AUC")
    axes[0].set_xlabel("Valor (%)")
    _setup_axis(axes[0], grid_axis="x")
    axes[0].legend(frameon=False, loc="lower right")

    axes[1].barh(y - height / 2, frame["val_accuracy"] * 100, height=height, color=COLORS["blue"], alpha=0.9, label="Validação")
    axes[1].barh(y + height / 2, frame["test_accuracy"] * 100, height=height, color=COLORS["green"], alpha=0.9, label="Teste")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(frame["label"])
    axes[1].set_xlim(78, 93)
    axes[1].set_title("(b) Acurácia")
    axes[1].set_xlabel("Valor (%)")
    _setup_axis(axes[1], grid_axis="x")
    axes[1].legend(frameon=False, loc="lower right")
    _save(fig, "03_summary_metrics.png")


def plot_exp03_learning_curves() -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    axes = axes.ravel()
    palette = [
        COLORS["green"],
        COLORS["blue"],
        COLORS["orange"],
        COLORS["red"],
        COLORS["light_blue"],
        COLORS["rose"],
    ]
    for ax, (label, csv_text), color in zip(axes, EXP03_HISTORIES.items(), palette):
        history = _df(csv_text)
        ax2 = ax.twinx()
        ax.plot(history["epoch"], history["val_auc"] * 100, color=color, marker="o", lw=2.0, ms=4, label="AUC validação")
        ax.plot(history["epoch"], history["val_accuracy"] * 100, color=COLORS["gray"], marker="s", ms=4, lw=1.8, linestyle="--", label="Acurácia validação")
        ax2.plot(history["epoch"], history["train_loss"], color=COLORS["ink"], alpha=0.45, linestyle=":", lw=1.8, label="Perda de treino")
        ax.set_ylim(84, 97)
        ax2.set_ylim(0, max(0.5, float(history["train_loss"].max()) * 1.1))
        ax.set_title(label, fontsize=10)
        if ax in axes[4:]:
            ax.set_xlabel("Época")
        ax.set_ylabel("Valor (%)")
        ax2.set_ylabel("Perda")
        _setup_axis(ax)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="lower right")
    _save(fig, "03_learning_curves.png")


def plot_exp04_summary() -> None:
    frame = _df(EXP04_LEADERBOARD_CSV)
    frame["label"] = frame["loss"].replace({"TripletMarginLoss": "Triplet", "ArcFace": "ArcFace"})
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6))
    metrics = [
        ("val_auc", "test_auc", "AUC", "Validação", "Teste"),
        ("val_accuracy", "test_accuracy", "Acurácia", "Validação", "Teste"),
        ("tar_at_far_1pct", "tar_at_far_0_1pct", "TAR em FAR baixo", "FAR 1%", "FAR 0,1%"),
    ]
    width = 0.34
    x = np.arange(len(frame))
    for ax, (left, right, title, left_label, right_label) in zip(axes, metrics):
        scale = 100 if title != "TAR em FAR baixo" else 100
        ax.bar(x - width / 2, frame[left] * scale, width=width, color=COLORS["blue"], label=left_label)
        ax.bar(x + width / 2, frame[right] * scale, width=width, color=COLORS["green"], label=right_label)
        ax.set_xticks(x)
        ax.set_xticklabels(frame["label"])
        ymin = float(frame[[left, right]].min().min()) * 100 - 5
        ax.set_ylim(ymin, 100)
        ax.set_title(title)
        ax.set_ylabel("Valor (%)")
        _setup_axis(ax)
        ax.legend(frameon=False, fontsize=8)
    _save(fig, "04_summary_metrics.png")


def plot_exp04_missing_curves_note() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    ax.axis("off")
    lines = [
        "Exp 04: artefatos persistidos recuperados",
        "",
        "Disponivel: leaderboard final, aggregate/summary e verification_grade.png.",
        "Nao encontrado no Drive: training_history.csv ou training_curves.png por run.",
        "",
        "Conclusao para o relatorio:",
        "1. usar 04_summary_metrics.png para comparacao quantitativa final;",
        "2. usar verification_grade.png salvo no Drive como figura auxiliar, se necessario;",
        "3. reexportar os historicos do 04 caso voce queira curvas por epoca no texto final.",
    ]
    ax.text(
        0.02,
        0.95,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=12,
        color=COLORS["ink"],
        family="DejaVu Sans",
    )
    _save(fig, "04_learning_curves_missing.png")


def write_manifest() -> None:
    manifest = OUT_DIR / "README.md"
    manifest.write_text(
        "\n".join(
            [
                "# Cat Report Figures",
                "",
                "Arquivos gerados por `scripts/generate_cat_report_figures.py`.",
                "",
                "## Exp 02",
                "- `02_training_curves.png`: convergencia de treino/validacao da versao corrigida com 19 racas.",
                "- `02_breed_metrics.png`: recall e F1 por raca.",
                "- `02_confusion_matrix.png`: matriz completa.",
                "- `02_top_confusions.png`: principais confusoes para discutir qualitativamente.",
                "- `02_error_mosaic.png`: exemplos de confusao entre racas conhecidas no artefato de predições salvo.",
                "- `02_unknown_mosaic.png`: nota de nao aplicabilidade da antiga classe Raça Desconhecida.",
                "",
                "## Exp 03",
                "- `03_summary_metrics.png`: comparacao final entre backbones/losses.",
                "- `03_learning_curves.png`: painel com curvas por run.",
                "",
                "## Exp 04",
                "- `04_summary_metrics.png`: comparacao final ArcFace vs Triplet.",
                "- `04_learning_curves_missing.png`: nota de lacuna dos artefatos historicos.",
                "- `04_verification_grade_drive.png`: artefato visual original recuperado do Drive.",
                "",
                "## Observacao",
                "- O `Exp 02` foi atualizado para usar as 19 racas originais do `CatBreedsRefined-v2`, sem `breed_unknown`.",
                "- Os historicos por epoca do `04` nao apareceram entre os artefatos persistidos no Drive recuperados em 2026-05-10.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    _ensure_out()
    _configure()
    plot_exp02_training_curves()
    plot_exp02_breed_metrics()
    plot_exp02_confusion_matrix()
    plot_exp02_top_confusions()
    plot_exp02_error_mosaic()
    plot_exp02_unknown_mosaic()
    plot_exp03_summary()
    plot_exp03_learning_curves()
    plot_exp04_summary()
    plot_exp04_missing_curves_note()
    write_manifest()
    print(f"Generated figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
