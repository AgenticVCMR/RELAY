# RELAY

Code for **Towards Agentic Video Corpus Moment Retrieval**.

[Paper](https://arxiv.org/abs/2611.29877) | [Project page](https://agenticvcmr.github.io)

Video corpus moment retrieval (VCMR) finds the video and the time interval that match a text query in a corpus of
videos. RELAY is a training-free framework for VCMR. It processes a batch of queries in three stages, and each stage
has a memory that all queries of the batch share:

1. **Search with a query bank.** An embedding model scores each video by its best-matching frame. The query bank
   penalizes videos that score highly for many other queries in the batch.
2. **Ranking with video notes.** A VLM writes notes on each candidate video once. An LLM ranks the candidates of each
   query from these notes, and reciprocal rank fusion combines this ranking with the search ranking.
3. **Localization with video prompt caching.** A VLM predicts the start and end of the moment in the top-ranked video.
   The queries of a video share its frames through the prompt cache.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...
```

The embed step runs Qwen3-VL-Embedding-2B on a GPU and needs the FFmpeg libraries for torchcodec. The other steps run
on a CPU and call gpt-6-luna through the OpenAI API.

## Data

The annotations of Charades-FIG, DiDeMo-FIG and ActivityNet-FIG are in
[VERIFIED](https://github.com/hlchen23/VERIFIED) (`fine-grained-anno/`). The test splits are
`charades_fig_test.jsonl`, `didemo_fig_test.jsonl` and `activitynet_fig_val_2.jsonl`. Put the videos of a split
(from Charades-STA, DiDeMo and ActivityNet Captions) in one folder as `<video>.mp4`, named by the `video` field of the
annotations.

## Run

```bash
ANN=charades_fig_test.jsonl VIDEOS=videos OUT=runs/charades
python run.py embed    --annotations $ANN --videos $VIDEOS --features $OUT/features
python run.py search   --annotations $ANN --features $OUT/features --out $OUT
python run.py notes    --out $OUT --videos $VIDEOS
python run.py rank     --out $OUT
python run.py localize --out $OUT --videos $VIDEOS
python run.py evaluate --annotations $ANN --out $OUT
```

The query bank holds every query of the annotation file. Each step skips what it has already written to `$OUT`, so it
resumes when run again. `evaluate` prints VR R@1 and R@10 and VCMR R@1 at IoU 0.5 and 0.7, for the predicted interval
and for the interval widened by 2 s on each side (`--margin`).

## Citation

```bibtex
@article{xu2026towards,
  title   = {Towards Agentic Video Corpus Moment Retrieval},
  author  = {Xu, Chenwei and Wu, Shang and Pan, Zhenyu and Zhang, Jianshu and Maneriker, Pranav and Lu, Lie and
             Du, Fan and Li, Manling and Liu, Han},
  journal = {arXiv preprint arXiv:2611.29877},
  year    = {2026}
}
```
