import copy
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List


class EmbeddingModel:
    """Thin wrapper around TfidfVectorizer that exposes an embed() interface.

    Used for demos and tests.  In production you would swap this for an
    API-backed embedding model (OpenAI, Cohere, local sentence-transformers).
    """

    def __init__(self, max_features: int = 500):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, stop_words="english"
        )
        self._fitted = False
        self._feature_permutation = None
        self._feature_scales = None

    def fit(self, texts: List[str]) -> "EmbeddingModel":
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        embs = self.vectorizer.transform(texts).toarray()
        if self._feature_permutation is not None:
            embs = embs[:, self._feature_permutation]
        if self._feature_scales is not None:
            embs = embs * self._feature_scales
        return embs


class DriftSimulator:
    """Creates drifted copies of an EmbeddingModel for testing.

    Drift is simulated with two combined effects:

    1. Partial column permutation: a fraction of embedding dimensions are
       shuffled, so the semantic meaning of each dimension changes.  This
       is the primary driver of cross-model retrieval degradation (querying
       a v1 index with v2 embeddings gives poor results).

    2. Feature reweighting: all dimensions are scaled by log-normal random
       factors.  This changes pairwise similarity structure, making drift
       detectable by the DriftMonitor.

    Together these mirror what happens when an embedding provider retrains
    their model: features are reorganized and reweighted.
    """

    @staticmethod
    def create_drifted_model(
        base_model: EmbeddingModel,
        drift_severity: float = 0.6,
        seed: int = 42,
    ) -> EmbeddingModel:
        """Return a new EmbeddingModel whose embedding space has shifted.

        Parameters
        ----------
        base_model : EmbeddingModel
            The fitted model to drift from.
        drift_severity : float
            Fraction of dimensions to permute, in [0, 1].
        seed : int
            Random seed for reproducibility.
        """
        drifted = copy.deepcopy(base_model)

        rng = np.random.RandomState(seed)
        n = len(base_model.vectorizer.idf_)

        # Partial column permutation
        perm = np.arange(n)
        n_swap = max(2, int(n * drift_severity))
        swap_indices = rng.choice(n, n_swap, replace=False)
        perm[swap_indices] = rng.permutation(perm[swap_indices])
        drifted._feature_permutation = perm

        # Log-normal feature reweighting
        drifted._feature_scales = rng.lognormal(mean=0.0, sigma=2.5, size=n)

        return drifted
