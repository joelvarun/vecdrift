# VecDrift

Detect when your embedding model silently changes and your vector index goes stale.

## Problem

Embedding model providers (OpenAI, Cohere, Google, and others) periodically retrain and update their models. When this happens, new embeddings live in a subtly different vector space than the ones already stored in your index. Queries start returning worse results, but nothing throws an error. Retrieval quality degrades silently, and you only notice when users complain or downstream metrics dip.

There is no standard tool for detecting this. Most teams either re-index on a fixed schedule (wasteful) or discover drift after it has already caused damage.

## What VecDrift Does

VecDrift monitors embedding model behavior using a small set of anchor texts with known pairwise similarity relationships. On each check, it re-embeds the anchors with the current model and compares the resulting similarity matrix to a stored reference. If the structure has shifted beyond a configurable threshold, it raises an alert and recommends re-indexing.

The core detection loop:

1. **Calibrate**: embed anchor texts, store their pairwise similarity matrix as a reference baseline.
2. **Check**: periodically re-embed anchors, compute new pairwise similarities, measure the drift score.
3. **Alert**: if drift exceeds the threshold, flag the model change.
4. **Recalibrate**: after re-indexing, update the reference baseline.

## Why This Is Interesting

Most embedding drift goes undetected because:

- The API contract does not change (same dimensions, same endpoint).
- Cosine similarities between new embeddings look reasonable in isolation.
- The problem only manifests as cross-model mismatch (old index, new queries).

VecDrift catches this by tracking the internal consistency of the embedding space over time, using the same information-theoretic principle behind statistical process control: when the distribution of pairwise similarities shifts, the model has changed.

## Architecture

System-level architecture diagram showing the monitoring loop, from anchor embedding through drift detection to re-indexing:

[View the architecture diagram on FigJam](https://www.figma.com/board/6dbZWywJlUissVtZkbuA9o)

The diagram shows how VecDrift sits between the embedding provider and the vector index, probing for drift without interfering with normal retrieval operations.

```mermaid
graph LR
    A[Anchor Texts] --> B[Embed with Current Model]
    B --> C[Compute Pairwise Similarities]
    C --> D{Compare to Reference}
    D -->|Below Threshold| E[No Action]
    D -->|Above Threshold| F[Alert: Drift Detected]
    F --> G[Trigger Re-indexing]
    G --> H[Recalibrate Reference]
```

## Results

![Before vs After](docs/before_after.png)

The chart shows retrieval recall@5 over a 10-step timeline. At step 5, the embedding model is silently updated (simulated by applying feature permutation and log-normal reweighting to a TF-IDF model trained on the 20 Newsgroups dataset).

- **Without VecDrift** (red): recall drops from 0.937 to 0.736 (a 21.4% degradation) and stays there permanently. The system has no way to know the model changed.
- **With VecDrift** (green): the monitor detects drift at step 5 and triggers re-indexing. By step 6, recall recovers to 0.851, recovering most of the lost accuracy.

The post-drift average recall is 0.736 without monitoring versus 0.851 with monitoring, a 15.6% relative improvement. In production systems serving millions of queries, this gap translates directly to relevance degradation that compounds over time.

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the demo

```bash
python demo.py
```

This loads the 20 Newsgroups dataset, builds a retrieval index, simulates a model update, and walks through the full detection and recovery cycle. Expected output:

```
VecDrift Demo
============================================================

[1] Loading 20 Newsgroups dataset...
    3864 documents, 4 categories
    Index: 3091, Queries: 773, Anchors: 20

[2] Training embedding model v1...
    Baseline recall@5: 0.9366

[3] Calibrating drift monitor...
    Pre-drift check: score=0.000000, detected=False

[4] Simulating silent model update...
    Degraded recall@5: 0.7361
    Accuracy drop: 21.4%

[5] Running drift monitor against updated model...
    Drift score: 1.000000, detected: True
    ALERT: Embedding drift detected. Re-indexing recommended.

[6] Re-indexing with updated model...
    Restored recall@5: 0.8512
```

### Generate the benchmark chart

```bash
python benchmark.py
```

This runs the full timeline simulation and saves the comparison chart to `docs/before_after.png`.

### Use in your own code

```python
from vecdrift import DriftMonitor

# Your embedding function (wraps any provider)
def embed(texts):
    return your_embedding_model.encode(texts)

# Pick 20-50 diverse anchor texts from your domain
anchors = ["example anchor text 1", "example anchor text 2", ...]

monitor = DriftMonitor(anchors, embed, threshold=0.05)
monitor.calibrate()  # Store baseline

# Later (e.g. daily cron):
detected, score, details = monitor.check()
if detected:
    print(f"Drift detected (score={score:.4f}), re-index recommended")
    rebuild_your_index()
    monitor.recalibrate()
```

## Example Output

From a full demo run with 4 newsgroup categories, 3864 documents, and 20 anchor texts:

| Metric | Value |
|---|---|
| Baseline recall@5 (model v1, index v1) | 0.937 |
| Degraded recall@5 (model v2, index v1) | 0.736 |
| Restored recall@5 (model v2, index v2) | 0.851 |
| Drift score | 1.000 |
| Accuracy loss without monitor | 21.4% |
| Post-drift improvement with monitor | 15.6% relative |
