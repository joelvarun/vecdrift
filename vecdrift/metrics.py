import numpy as np
from scipy import stats


def pairwise_cosine_similarity(embeddings):
    """Compute the full pairwise cosine similarity matrix for a set of embeddings."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    normalized = embeddings / norms
    return normalized @ normalized.T


def drift_score(ref_sims, cur_sims):
    """Quantify drift between two pairwise similarity matrices.

    Returns a float in [0, 1] where 0 means no drift and values closer
    to 1 indicate larger drift.

    Combines two signals:
    - Relative norm of the difference (sensitive to magnitude changes)
    - Rank correlation loss (sensitive to ordering changes)

    The combined metric catches both types of embedding drift: models
    that change feature magnitudes and models that reorganize their
    representation space.
    """
    mask = np.triu_indices_from(ref_sims, k=1)
    ref_flat = ref_sims[mask]
    cur_flat = cur_sims[mask]
    if len(ref_flat) < 2:
        return 0.0

    # Magnitude-based: normalized Frobenius distance
    diff_norm = np.linalg.norm(ref_flat - cur_flat)
    ref_norm = np.linalg.norm(ref_flat)
    mag_score = diff_norm / max(ref_norm, 1e-10)

    # Rank-based: Spearman correlation loss
    corr, _ = stats.spearmanr(ref_flat, cur_flat)
    if np.isnan(corr):
        rank_score = 1.0
    else:
        rank_score = (1.0 - corr) / 2.0

    # Take the maximum of both signals
    score = max(mag_score, rank_score)
    return float(np.clip(score, 0.0, 1.0))


def retrieval_recall(query_embs, query_labels, index_embs, index_labels, k=5):
    """Compute recall@k for a retrieval task.

    For each query, check whether at least one of the top-k nearest
    neighbours (by cosine similarity) shares the same label.
    """
    q_norms = np.linalg.norm(query_embs, axis=1, keepdims=True)
    i_norms = np.linalg.norm(index_embs, axis=1, keepdims=True)
    q_norm = query_embs / np.maximum(q_norms, 1e-10)
    i_norm = index_embs / np.maximum(i_norms, 1e-10)
    sims = q_norm @ i_norm.T

    hits = 0
    for i in range(len(query_labels)):
        top_k = np.argsort(sims[i])[-k:]
        if query_labels[i] in index_labels[top_k]:
            hits += 1
    return hits / len(query_labels)
