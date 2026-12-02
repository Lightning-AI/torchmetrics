"""Multilabel Classification on Imbalanced Data
==================================================

Imagine building a screening tool that checks medical images for several conditions at once. Some conditions are
common, others are rare. A single image can show more than one condition, so this is a multilabel problem.

When some labels are rare, the metric you choose matters a lot. In this example we generate synthetic predictions
for three conditions with very different frequencies, and show:

* why accuracy can look excellent for a model that finds nothing,
* how AUROC and average precision tell different stories for rare labels,
* how to look at per-label scores instead of only the macro average,
* how to plot ROC and precision-recall curves with the built-in ``.plot()`` method.
"""

# %%
# Import necessary libraries

import matplotlib.pyplot as plt
import torch

from torchmetrics.classification import (
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelAveragePrecision,
    MultilabelPrecisionRecallCurve,
    MultilabelROC,
)

torch.manual_seed(42)

# %%
# Generate synthetic labels: one common, one uncommon and one rare condition

num_samples = 2000
label_names = ["common", "uncommon", "rare"]
prevalence = torch.tensor([0.30, 0.08, 0.02])  # fraction of samples that have each condition

target = (torch.rand(num_samples, len(label_names)) < prevalence).int()
print("Positive samples per label:", dict(zip(label_names, target.sum(dim=0).tolist())))


def show(title: str, values: torch.Tensor) -> None:
    """Print one value per label, rounded to three decimals."""
    print(title, ", ".join(f"{name} {value:.3f}" for name, value in zip(label_names, values.tolist())))


# %%
# Generate model scores. The model is equally good at separating sick from healthy samples for every label:
# positives get a higher score, plus some random noise.


def simulate_scores(target: torch.Tensor, separation: float = 2.0) -> torch.Tensor:
    """Return probabilities that are higher for positive samples, with Gaussian noise."""
    logits = separation * target.float() + torch.randn(target.shape) - separation / 2
    return torch.sigmoid(logits)


preds = simulate_scores(target)

# %%
# Accuracy can be misleading. A "lazy" model that predicts no condition for any sample still reaches
# around 98% accuracy on the rare label, because almost every sample is negative. Our model, which actually
# finds most of the positive samples, gets a *lower* accuracy on that label, because of its false alarms.

lazy_preds = torch.zeros_like(preds)
accuracy = MultilabelAccuracy(num_labels=len(label_names), average=None)
show("Accuracy, lazy model:", accuracy(lazy_preds, target))
show("Accuracy, our model: ", accuracy(preds, target))

# %%
# AUROC measures how well the model ranks positive samples above negative ones (0.5 = random, 1.0 = perfect).
# Because the model separates every label equally well, AUROC is similar for all three labels, even the rare one.

auroc = MultilabelAUROC(num_labels=len(label_names), average=None)
show("AUROC per label:", auroc(preds, target))
print(f"AUROC macro: {MultilabelAUROC(num_labels=len(label_names))(preds, target).item():.3f}")

# %%
# Average precision summarizes the precision-recall curve: when the model raises an alarm, how often is it right?
# Its random baseline is the label's prevalence, not 0.5. For the rare label, the same quality of ranking produces
# many false alarms relative to the few true positives, so average precision drops sharply.

average_precision = MultilabelAveragePrecision(num_labels=len(label_names), average=None)
ap_scores = average_precision(preds, target)
for name, ap, base in zip(label_names, ap_scores.tolist(), prevalence.tolist()):
    print(f"{name:>9}: average precision {ap:.3f} (random baseline {base:.2f})")

# %%
# Plot both curves for every label with the built-in ``.plot()`` method. The ROC curves look alike,
# while the precision-recall curve of the rare label sits much lower. (The ROC legend shows each label's AUROC;
# for the precision-recall curves, use the average precision values printed above.)

roc = MultilabelROC(num_labels=len(label_names))
roc.update(preds, target)
pr_curve = MultilabelPrecisionRecallCurve(num_labels=len(label_names))
pr_curve.update(preds, target)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
roc.plot(score=True, ax=axes[0])
pr_curve.plot(ax=axes[1])
axes[0].set_title("ROC curves (labels 0 = common, 1 = uncommon, 2 = rare)")
axes[1].set_title("Precision-recall curves")
plt.tight_layout()
plt.show()

# %%
# Takeaways:
#
# * Accuracy is a poor choice for imbalanced labels: predicting "no condition" everywhere already scores highly.
# * AUROC tells you how well the model ranks samples and is not affected by how rare a label is.
# * Average precision tells you how trustworthy the positive predictions are, and should be compared with the
#   label's prevalence. Report it for rare labels.
# * Look at per-label scores (``average=None``): a good macro average can hide a weak rare label.
