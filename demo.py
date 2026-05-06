"""
VecDrift Demo

Walks through a realistic scenario:
1. Build a document retrieval index with embedding model v1.
2. Measure baseline retrieval recall.
3. Simulate a silent model update (v2).
4. Show retrieval degradation when index and queries use different models.
5. Use DriftMonitor to detect the mismatch.
6. Re-index and show accuracy recovery.
"""

import numpy as np
from sklearn.datasets import fetch_20newsgroups

from vecdrift import DriftMonitor
from vecdrift.metrics import retrieval_recall
from vecdrift.simulator import EmbeddingModel, DriftSimulator


def main():
    print("VecDrift Demo")
    print("=" * 60)

    # --- 1. Load data ---
    print("\n[1] Loading 20 Newsgroups dataset...")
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
    print(f"    {len(texts)} documents, {len(categories)} categories")

    # --- 2. Train / test split ---
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(texts))
    split = int(len(texts) * 0.8)
    idx_train, idx_test = perm[:split], perm[split:]

    index_texts = [texts[i] for i in idx_train]
    index_labels = labels[idx_train]
    query_texts = [texts[i] for i in idx_test]
    query_labels = labels[idx_test]

    # --- 3. Select anchor texts (5 per category) ---
    anchor_texts = []
    for cat in range(len(categories)):
        cat_ids = [i for i, la in enumerate(labels) if la == cat][:5]
        anchor_texts.extend([texts[i] for i in cat_ids])
    print(f"    Index: {len(index_texts)}, Queries: {len(query_texts)}, Anchors: {len(anchor_texts)}")

    # --- 4. Fit model v1 and measure baseline ---
    print("\n[2] Training embedding model v1...")
    model_v1 = EmbeddingModel(max_features=500)
    model_v1.fit(texts)

    index_embs = model_v1.embed(index_texts)
    query_embs = model_v1.embed(query_texts)

    baseline = retrieval_recall(query_embs, query_labels, index_embs, index_labels, k=5)
    print(f"    Baseline recall@5: {baseline:.4f}")

    # --- 5. Calibrate drift monitor ---
    print("\n[3] Calibrating drift monitor...")
    monitor = DriftMonitor(anchor_texts, model_v1.embed, threshold=0.05)
    monitor.calibrate()

    detected, score, details = monitor.check()
    print(f"    Pre-drift check: score={score:.6f}, detected={detected}")

    # --- 6. Simulate silent model update ---
    print("\n[4] Simulating silent model update...")
    model_v2 = DriftSimulator.create_drifted_model(model_v1, drift_severity=0.6, seed=42)

    query_embs_v2 = model_v2.embed(query_texts)
    degraded = retrieval_recall(query_embs_v2, query_labels, index_embs, index_labels, k=5)
    drop_pct = (baseline - degraded) / baseline * 100
    print(f"    Degraded recall@5: {degraded:.4f}")
    print(f"    Accuracy drop: {drop_pct:.1f}%")

    # --- 7. Drift monitor detects shift ---
    print("\n[5] Running drift monitor against updated model...")
    check_monitor = DriftMonitor(anchor_texts, model_v2.embed, threshold=0.05)
    check_monitor.reference_similarities = monitor.reference_similarities
    detected, score, details = check_monitor.check()
    print(f"    Drift score: {score:.6f}, detected: {detected}")
    if detected:
        print("    ALERT: Embedding drift detected. Re-indexing recommended.")

    # --- 8. Re-index and verify recovery ---
    print("\n[6] Re-indexing with updated model...")
    index_embs_v2 = model_v2.embed(index_texts)
    restored = retrieval_recall(query_embs_v2, query_labels, index_embs_v2, index_labels, k=5)
    recovery_pct = (restored - degraded) / (baseline - degraded) * 100 if baseline != degraded else 100
    print(f"    Restored recall@5: {restored:.4f}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Baseline recall@5 (v1/v1):                 {baseline:.4f}")
    print(f"  Degraded recall@5 (v2 query, v1 index):    {degraded:.4f}")
    print(f"  Restored recall@5 (v2/v2, after re-index): {restored:.4f}")
    print(f"  Drift score:                               {score:.6f}")
    print(f"  Drift detected:                            {detected}")
    print(f"  Accuracy loss without monitor:              {drop_pct:.1f}%")
    print(f"  Accuracy recovered after re-index:          {recovery_pct:.1f}%")


if __name__ == "__main__":
    main()
