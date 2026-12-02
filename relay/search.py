"""Search: every video scored by its best-matching frame, minus its bias over the query bank; the top K per query."""

from pathlib import Path

import numpy as np

K = 10  # candidate videos per query
BANK_COUNT = 20  # K_b: the highest scores of a video over the bank that give its bias
BANK_WEIGHT = 0.75  # alpha: the strength of the penalty


def bank_normalized(scores, count=BANK_COUNT, weight=BANK_WEIGHT):
    """[query, video] scores minus ``weight`` times each video's bias: the mean of its ``count`` highest scores over all
    queries, which form the query bank."""
    top = -np.sort(-scores, axis=0)[:min(count, len(scores))]
    return scores - weight * top.mean(axis=0, keepdims=True)


def search(features):
    """{query id: its top K videos, best first} and {video: duration} from the output of relay/embed.py."""
    features = Path(features)
    data = np.load(features / "queries.npz")
    ids, queries = [str(i) for i in data["desc_id"]], data["features"].astype(np.float32).T
    videos = sorted(path.stem for path in (features / "frames").glob("*.npz"))
    scores, durations = np.zeros((len(ids), len(videos)), np.float32), {}
    for j, video in enumerate(videos):
        frames = np.load(features / "frames" / f"{video}.npz")
        scores[:, j] = (frames["features"].astype(np.float32) @ queries).max(axis=0)
        durations[video] = float(frames["duration"])
    ranked = np.argsort(-bank_normalized(scores), axis=1, kind="stable")[:, :K]
    return {i: [videos[j] for j in row] for i, row in zip(ids, ranked)}, durations
