"""
Generates the before/after comparison chart for VecDrift.

Simulates a 10-step timeline where an embedding model is silently updated
at step 5.  Compares retrieval accuracy with and without drift monitoring.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups

from vecdrift import DriftMonitor
from vecdrift.metrics import retrieval_recall
from vecdrift.simulator import EmbeddingModel, DriftSimulator


def main():
    print("Generating before/after comparison chart...")

    # --- Load data ---
    categories = [
        "sci.space",
        "rec.sport.baseball",
        "comp.graphics",
        "talk.politics.guns",
    ]
    data = fetch_20newsgroups(
        subset="all",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    texts = data.data
    labels = np.array(data.target)

    rng = np.random.RandomState(0)
    perm = rng.permutation(len(texts))
    split = int(len(texts) * 0.8)
    idx_train, idx_test = perm[:split], perm[split:]

    index_texts = [texts[i] for i in idx_train]
    index_labels = labels[idx_train]
    query_texts = [texts[i] for i in idx_test]
    query_labels = labels[idx_test]

    anchor_texts = []
    for cat in range(len(categories)):
        cat_ids = [i for i, la in enumerate(labels) if la == cat][:5]
        anchor_texts.extend([texts[i] for i in cat_ids])

    # --- Fit models ---
    model_v1 = EmbeddingModel(max_features=500)
    model_v1.fit(texts)
    model_v2 = DriftSimulator.create_drifted_model(model_v1, drift_severity=0.6, seed=42)

    index_embs_v1 = model_v1.embed(index_texts)
    index_embs_v2 = model_v2.embed(index_texts)

    # --- Calibrate monitor ---
    monitor = DriftMonitor(anchor_texts, model_v1.embed, threshold=0.05)
    monitor.calibrate()

    # --- Simulate timeline ---
    num_steps = 10
    drift_step = 5

    acc_no_monitor = []
    acc_with_monitor = []
    drift_scores = []

    reindexed = False
    monitored_index = index_embs_v1.copy()

    for t in range(num_steps):
        if t < drift_step:
            current_model = model_v1
        else:
            current_model = model_v2

        query_embs = current_model.embed(query_texts)

        # Without monitor: index stays on v1 forever
        acc_no = retrieval_recall(
            query_embs, query_labels, index_embs_v1, index_labels, k=5
        )
        acc_no_monitor.append(acc_no)

        # With monitor: check and re-index if drift detected
        if t >= drift_step and not reindexed:
            check_mon = DriftMonitor(anchor_texts, current_model.embed, threshold=0.05)
            check_mon.reference_similarities = monitor.reference_similarities
            detected, score, _ = check_mon.check()
            drift_scores.append(score)

            if detected:
                # Re-index takes effect next step
                reindexed = True
                monitored_index = index_embs_v2.copy()
                # First step after detection still uses old index
                acc_w = retrieval_recall(
                    query_embs, query_labels, index_embs_v1, index_labels, k=5
                )
                acc_with_monitor.append(acc_w)
                print(f"  t={t}: no_mon={acc_no:.4f}, with_mon={acc_w:.4f}, "
                      f"drift={score:.4f} [DETECTED, re-indexing]")
                continue
        else:
            drift_scores.append(0.0)

        acc_w = retrieval_recall(
            query_embs, query_labels, monitored_index, index_labels, k=5
        )
        acc_with_monitor.append(acc_w)
        print(f"  t={t}: no_mon={acc_no:.4f}, with_mon={acc_w:.4f}, "
              f"drift={drift_scores[-1]:.4f}")

    # --- Generate chart ---
    os.makedirs("docs", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    steps = list(range(num_steps))

    ax.plot(
        steps, acc_no_monitor,
        "o-", color="#d62728", linewidth=2.5, markersize=8,
        label="Without Drift Monitor",
    )
    ax.plot(
        steps, acc_with_monitor,
        "s-", color="#2ca02c", linewidth=2.5, markersize=8,
        label="With Drift Monitor (VecDrift)",
    )

    ax.axvline(x=drift_step - 0.5, color="#555555", linestyle="--", alpha=0.7)
    ax.text(
        drift_step - 0.4,
        max(max(acc_no_monitor), max(acc_with_monitor)) * 0.97,
        "Model update",
        fontsize=10, color="#555555", va="top",
    )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Retrieval Recall@5", fontsize=12)
    ax.set_title(
        "Retrieval Accuracy: With vs Without Embedding Drift Monitoring",
        fontsize=13,
    )
    ax.legend(fontsize=11, loc="lower left")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(steps)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("docs/before_after.png", dpi=150)
    print(f"\nChart saved to docs/before_after.png")

    # --- Print summary ---
    avg_no = np.mean(acc_no_monitor[drift_step:])
    avg_with = np.mean(acc_with_monitor[drift_step + 1:])  # exclude detection step
    baseline = np.mean(acc_no_monitor[:drift_step])
    print(f"\nBaseline recall@5 (pre-drift):          {baseline:.4f}")
    print(f"Post-drift avg recall@5 (no monitor):   {avg_no:.4f}")
    print(f"Post-drift avg recall@5 (with monitor): {avg_with:.4f}")
    improvement = avg_with - avg_no
    print(f"Improvement from drift monitoring:       +{improvement:.4f} "
          f"({improvement / avg_no * 100:.1f}% relative)")


if __name__ == "__main__":
    main()
