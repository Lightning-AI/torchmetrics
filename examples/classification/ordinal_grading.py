"""
Comparing ordinal classifiers with quadratic weighted kappa
===========================================================

Suppose two classifiers grade retinal images on an ordered scale from 0 to 4.
Both predict 16 of 20 grades correctly. Does it matter how far the other four
predictions are from the reference grades?

We use synthetic labels and predictions, so no images or trained models are needed.
"""

import matplotlib.pyplot as plt
import torch

from torchmetrics.classification import MulticlassAccuracy, MulticlassCohenKappa, MulticlassConfusionMatrix

# %%
# Start with four images per grade. Change the last prediction in each group
# of four, keeping grade 2 correct. Both classifiers make mistakes on the same
# images and predict each grade equally often.

target = torch.arange(5).repeat_interleave(4)
near = target.clone()
far = target.clone()
near[3::4] = torch.tensor([1, 0, 2, 4, 3])
far[3::4] = torch.tensor([3, 4, 2, 0, 1])

# %%
# Micro accuracy counts every incorrect prediction equally. Quadratically
# weighted Cohen's kappa measures agreement relative to chance and weights
# each disagreement by the squared distance between grades.

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, name, preds in zip(axes, ["One grade away", "Three grades away"], [near, far]):
    accuracy = MulticlassAccuracy(num_classes=5, average="micro")(preds, target)
    kappa = MulticlassCohenKappa(num_classes=5, weights="quadratic")(preds, target)
    print(f"{name}: accuracy={accuracy:.0%}, quadratic kappa={kappa:.2f}")

    matrix = MulticlassConfusionMatrix(num_classes=5)
    matrix.plot(matrix(preds, target), ax=ax)
    ax.set_title(f"{name}\nAccuracy {accuracy:.0%} | Quadratic kappa {kappa:.2f}")

plt.show()

# %%
# Both matrices have 16 observations on the diagonal. The four errors in
# the right panel are three grades away, so they carry nine times the
# disagreement weight. With the same grade frequencies, the expected
# disagreement is unchanged. Kappa drops from 0.95 to 0.55 at 80% accuracy.
# Quadratic weighting makes sense only when the grade order and this penalty
# reflect what matters for the task.
