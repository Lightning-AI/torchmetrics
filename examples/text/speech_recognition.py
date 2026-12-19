"""Speech recognition error rates by group
==========================================

A speech recognizer can have a low overall error rate even when it transcribes
one group poorly. Compare word error rate (WER) and character error rate (CER)
for two fictional speaker groups with unequal numbers of recordings.
"""

# %%
# These synthetic transcripts repeat a short command to isolate the effect of
# group size. In group A, the recognizer gets all nine recordings right. In
# group B, it drops two words from the only recording. The strings are already
# lowercased and contain no punctuation.

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from torchmetrics.functional.text import char_error_rate, word_error_rate

references = ["turn on the light"] * 10
predictions = ["turn on the light"] * 9 + ["turn light"]
groups = ["A"] * 9 + ["B"]

# %%
# Corpus WER divides the total number of word edits by the total number of
# reference words. CER uses characters, including spaces. Here WER splits
# on whitespace. For languages without word separators, choose a suitable
# segmentation before computing WER.

fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for ax, metric, title in zip(axes, [word_error_rate, char_error_rate], ["Word error rate", "Character error rate"]):
    corpus_rate = metric(predictions, references)
    group_rates = []
    for group in sorted(set(groups)):
        indices = [i for i, label in enumerate(groups) if label == group]
        preds = [predictions[i] for i in indices]
        target = [references[i] for i in indices]
        group_rates.append(metric(preds, target).item())

    group_mean = sum(group_rates) / len(group_rates)
    rates = [corpus_rate.item(), *group_rates, group_mean]
    bars = ax.bar(["Corpus", "A (9)", "B (1)", "Group\nmean"], rates, color=["C0", "C1", "C1", "C2"])
    ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in rates], padding=3)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set(title=title, ylim=(0, 0.6), xlabel="Group sizes in parentheses")

plt.show()

# %%
# The same two missing words give a corpus WER of 2/40 (5%) and a group B
# WER of 2/4 (50%). Giving both groups equal weight yields a mean WER of 25%.
# The corpus rate describes errors per reference word across all recordings.
# The group mean gives each group the same influence regardless of its size.
# Report the group sizes too: one recording cannot establish how well the
# recognizer generalizes to other speakers in group B.
