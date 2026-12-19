"""Static figures for the notebooks and the README."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from .data import LABELS, TARGET, zone

BLUE, ORANGE, GREY = "#2b6ca3", "#d9772b", "#8a8f98"


def _axes(ax, size):
    ax = ax or plt.subplots(figsize=size, layout="constrained")[1]
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def lab_heatmap(df, ax=None):
    """Share of diabetes for every combination of HbA1c and glucose."""
    ax = _axes(ax, (9, 5.6))
    table = df.pivot_table(index="HbA1c_level", columns="blood_glucose_level", values=TARGET)
    image = ax.imshow(table, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=45)
    ax.set_yticks(range(table.shape[0]), table.index)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        if 0 < value < 1:
            ax.text(j, i, f"{100 * value:.0f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel(LABELS["blood_glucose_level"])
    ax.set_ylabel(LABELS["HbA1c_level"])
    ax.set_title("Records with diabetes (%) by laboratory values", loc="left")
    ax.figure.colorbar(image, ax=ax, label="Share with diabetes")
    return ax


def precision_recall(y, curves, rule_point=None, ax=None):
    """Precision-recall curves from a dict of name -> probabilities."""
    ax = _axes(ax, (7, 4.8))
    for (name, probability), color in zip(curves.items(), [BLUE, ORANGE, GREY]):
        precision, recall, _ = precision_recall_curve(y, probability)
        ax.plot(recall, precision, color=color, label=name, linewidth=2)
    if rule_point:
        ax.scatter(*rule_point, color="black", zorder=3, label="Two-threshold rule")
    ax.axhline(np.mean(y), color="black", linestyle=":", linewidth=1, label="Share of positives")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03))
    ax.legend(frameon=False, loc="lower left")
    return ax


def importance_bars(series, ax=None):
    """Horizontal bars with the mean absolute SHAP value of each feature."""
    ax = _axes(ax, (7, 3.4))
    series = series.sort_values()
    ax.barh([LABELS[name] for name in series.index], series, color=BLUE)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    return ax


def shap_by_value(values, X, features, seed=0, sample=3000):
    """SHAP value against feature value, coloured by zone of the laboratory values."""
    rows = X.sample(min(sample, len(X)), random_state=seed).index
    mixed = zone(X.loc[rows]) == "mixed"
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.6), layout="constrained")
    for ax, feature in zip(np.atleast_1d(axes), features):
        ax.spines[["top", "right"]].set_visible(False)
        for mask, color, label in [(~mixed, GREY, "labs decide"), (mixed, ORANGE, "mixed zone")]:
            ax.scatter(X.loc[rows, feature][mask], values.loc[rows, feature][mask],
                       s=6, alpha=0.5, color=color, label=label)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel(LABELS[feature])
    np.atleast_1d(axes)[0].set_ylabel("SHAP value (log-odds)")
    np.atleast_1d(axes)[0].legend(frameon=False, markerscale=2)
    return fig
