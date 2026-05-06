import numpy as np
from typing import Callable, List, Dict, Any, Tuple, Optional

from .metrics import pairwise_cosine_similarity, drift_score


class DriftMonitor:
    """Monitors embedding model drift using anchor text probes.

    The idea is simple: maintain a small set of anchor texts whose pairwise
    similarity structure is known.  Periodically re-embed the anchors and
    compare the resulting similarity matrix to the stored reference.  If the
    rank correlation drops below a threshold, the embedding space has shifted
    and downstream indexes should be rebuilt.

    Parameters
    ----------
    anchor_texts : list of str
        A diverse set of texts spanning the domains in your index.
    embed_fn : callable
        A function that takes a list of strings and returns an ndarray of
        shape (n, dim).
    threshold : float
        Drift score above which an alert is raised.  Scores live in [0, 1].
    """

    def __init__(
        self,
        anchor_texts: List[str],
        embed_fn: Callable[[List[str]], np.ndarray],
        threshold: float = 0.05,
    ):
        self.anchor_texts = anchor_texts
        self.embed_fn = embed_fn
        self.threshold = threshold
        self.reference_similarities: Optional[np.ndarray] = None
        self.history: List[Dict[str, Any]] = []

    def calibrate(self) -> np.ndarray:
        """Embed anchors and store their pairwise similarities as reference."""
        ref_embs = self.embed_fn(self.anchor_texts)
        self.reference_similarities = pairwise_cosine_similarity(ref_embs)
        return self.reference_similarities

    def check(self) -> Tuple[bool, float, Dict[str, Any]]:
        """Probe for drift.

        Returns
        -------
        detected : bool
        score : float
        details : dict
        """
        if self.reference_similarities is None:
            raise RuntimeError("Call calibrate() before check()")

        current_embs = self.embed_fn(self.anchor_texts)
        current_sims = pairwise_cosine_similarity(current_embs)

        score = drift_score(self.reference_similarities, current_sims)
        detected = score > self.threshold

        record = {
            "drift_score": round(score, 6),
            "threshold": self.threshold,
            "detected": detected,
            "check_number": len(self.history) + 1,
        }
        self.history.append(record)
        return detected, score, record

    def recalibrate(self) -> None:
        """Reset the reference after a re-indexing event."""
        self.calibrate()

    def get_history(self) -> List[Dict[str, Any]]:
        """Return a copy of all past check results."""
        return list(self.history)
