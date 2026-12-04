"""Compare passage rankings for a retrieval-augmented assistant
============================================================

A support assistant can read only two passages per question. How does changing
the passage order affect its chance of seeing the first useful passage? Does it
still see every passage needed for an answer? This example uses two questions
with hand-labeled candidates to illustrate the difference.
"""

# %%
# The first question asks how to rotate an API key. Both the instructions for
# creating a replacement and for retiring the old key are relevant. The
# second question asks where to find an invoice and has one relevant passage.
# Keep the same candidates and judgments when comparing the two rankings.

import matplotlib.pyplot as plt
import torch

from torchmetrics.retrieval import RetrievalMRR, RetrievalRecall

query_ids = torch.tensor([0, 0, 0, 1, 1, 1])
relevant = torch.tensor([True, True, False, False, True, False])
rankings = {
    "Initial": torch.tensor([0.9, 0.7, 0.2, 0.8, 0.6, 0.1]),
    "Reranked": torch.tensor([0.9, 0.4, 0.6, 0.7, 0.8, 0.1]),
}

# %%
# Pass the query IDs as indexes so passages compete only within a question.
# MRR uses the rank of the first relevant passage, while recall counts how
# many of that question's relevant passages fit in the two available slots.

scores = {}
for name, preds in rankings.items():
    scores[name] = [
        RetrievalMRR(top_k=2)(preds, relevant, indexes=query_ids).item(),
        RetrievalRecall(top_k=2)(preds, relevant, indexes=query_ids).item(),
    ]

x = torch.arange(2).numpy()
fig, ax = plt.subplots()
for offset, (name, values) in zip([-0.2, 0.2], scores.items()):
    bars = ax.bar(x + offset, values, width=0.4, label=name)
    ax.bar_label(bars, fmt="%.2f")
ax.set(xticks=x, xticklabels=["MRR@2", "Recall@2"], ylabel="Mean across questions", ylim=(0, 1.15))
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Reranking moves the invoice passage to first place, increasing MRR from
# 0.75 to 1.00. It also drops the key-retirement passage to third place,
# reducing recall from 1.00 to 0.75. The first useful result arrives sooner,
# but the assistant loses part of the evidence for a complete answer.
