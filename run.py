"""RELAY on one VERIFIED split: embed (GPU), search, notes, rank, localize, evaluate. Each step writes to OUT and skips
what is already written, so a stopped step resumes when run again."""

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from relay import localize, notes
from relay.evaluate import evaluate
from relay.frames import read_frames
from relay.llm import LLM
from relay.search import search


def load(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def each(items, one, output, workers):
    """Appends the rows of ``one(item)`` to the JSONL ``output`` for every item, ``workers`` at once."""
    lock = threading.Lock()

    def write(item):
        try:
            rows = one(item)
        except Exception as error:
            print(f"failed: {error!r}"[:300], flush=True)
            return
        with lock, open(output, "a") as out:
            out.writelines(json.dumps(row) + "\n" for row in rows)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(write, items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["embed", "search", "notes", "rank", "localize", "evaluate"])
    parser.add_argument("--annotations", help="VERIFIED annotations (JSONL: video, time, desc_id, fig_desc)")
    parser.add_argument("--videos", help="folder of <video>.mp4")
    parser.add_argument("--features", help="folder of the search features (embed)")
    parser.add_argument("--out", help="folder of the run")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--margin", type=float, default=2.0, help="seconds added on each side of the moment (evaluate)")
    args = parser.parse_args()
    records = load(args.annotations) if args.annotations else []
    out = Path(args.out or ".")

    def reader(video):
        return lambda times: read_frames(Path(args.videos) / f"{video}.mp4", times)

    if args.step == "embed":
        from relay.embed import features
        features(records, args.videos, args.features)
        return
    if args.step == "search":
        ranked, durations = search(args.features)
        out.mkdir(parents=True, exist_ok=True)
        (out / "candidates.jsonl").write_text("".join(
            json.dumps({"desc_id": str(r["desc_id"]), "query": r["fig_desc"], "videos": ranked[str(r["desc_id"])]})
            + "\n" for r in records))
        (out / "durations.json").write_text(json.dumps(durations))
        return
    if args.step == "evaluate":
        ranked = {row["desc_id"]: row["videos"] for row in load(out / "ranking.jsonl")}
        moments = {row["desc_id"]: row["moment"] for row in load(out / "moments.jsonl")}
        durations = json.loads((out / "durations.json").read_text())
        for margin in (0.0, args.margin):
            scores = evaluate(records, ranked, moments, durations, margin)
            print(f"margin {margin:g} s: " + ", ".join(f"{name} {value:.2f}" for name, value in scores.items()))
        return

    durations = json.loads((out / "durations.json").read_text())
    candidates = load(out / "candidates.jsonl")
    vlm = LLM(args.model)
    if args.step == "notes":
        done = {row["video"] for row in load(out / "notes.jsonl")}
        videos = sorted({video for row in candidates for video in row["videos"]} - done)
        each(videos, lambda video: [{"video": video, "notes": notes.write(vlm, reader(video), durations[video])}],
             out / "notes.jsonl", args.workers)
    elif args.step == "rank":
        written = {row["video"]: row["notes"] for row in load(out / "notes.jsonl")}
        done = {row["desc_id"] for row in load(out / "ranking.jsonl")}

        def one(row):
            order = notes.rank(vlm, row["query"], [written[video] for video in row["videos"]])
            return [{"desc_id": row["desc_id"], "videos": [row["videos"][i] for i in notes.fuse(order)]}]
        each([row for row in candidates if row["desc_id"] not in done], one, out / "ranking.jsonl", args.workers)
    else:  # localize: one thread per top-ranked video, its queries one after another
        query = {row["desc_id"]: row["query"] for row in candidates}
        done = {row["desc_id"] for row in load(out / "moments.jsonl")}
        groups = defaultdict(list)
        for row in load(out / "ranking.jsonl"):
            if row["desc_id"] not in done:
                groups[row["videos"][0]].append(row["desc_id"])

        def one(group):
            video, keys = group
            read, duration = reader(video), durations[video]
            thread, rows = localize.video_thread(vlm, read, duration), []
            for key in keys:
                try:
                    moment = localize.localize(vlm, thread, read, query[key], duration)
                except Exception as error:
                    print(f"failed: {key}: {error!r}"[:300], flush=True)
                    continue
                rows.append({"desc_id": key, "video": video, "moment": list(moment)})
            return rows
        each(sorted(groups.items()), one, out / "moments.jsonl", args.workers)


if __name__ == "__main__":
    main()
