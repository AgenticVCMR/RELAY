"""VR R@1 and R@10, and VCMR R@1 at temporal IoU 0.5 and 0.7, over every annotated query."""

THRESHOLDS = (0.5, 0.7)


def iou(a, b):
    union = max(a[1], b[1]) - min(a[0], b[0])
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / union if union > 0 else 0.0


def widen(moment, margin, duration):
    """The moment widened by ``margin`` seconds on each side, inside [0, duration]."""
    return max(0.0, moment[0] - margin), min(duration, moment[1] + margin)


def evaluate(records, ranked, moments, durations, margin=0.0):
    """Percentages over ``records`` (VERIFIED annotations). ``ranked``: {query id: videos best first}; ``moments``:
    {query id: the predicted moment in its top-ranked video}. A query without them misses."""
    hits = {"VR R@1": 0, "VR R@10": 0, **{f"VCMR R@1 IoU {t}": 0 for t in THRESHOLDS}}
    for record in records:
        key, video = str(record["desc_id"]), record["video"]
        videos = ranked.get(key, [])
        hits["VR R@10"] += video in videos[:10]
        if not videos or videos[0] != video:
            continue
        hits["VR R@1"] += 1
        if key in moments:
            overlap = iou(widen(moments[key], margin, durations[video]), record["time"])
            for t in THRESHOLDS:
                hits[f"VCMR R@1 IoU {t}"] += overlap >= t
    return {name: 100 * count / len(records) for name, count in hits.items()}
