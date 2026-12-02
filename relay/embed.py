"""Search features: Qwen3-VL-Embedding-2B embeddings of every query and of every video's frames at 2 fps.

Writes FEATURES/queries.npz (desc_id, features) and FEATURES/frames/<video>.npz (times, features, duration). Videos whose
frame file exists are skipped, so a stopped run resumes.
"""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from PIL import Image
from torchcodec.decoders import VideoDecoder

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
INSTRUCTION = "Find a video that contains the following visual content."
FPS = 2.0
BATCH = 64


class RaiseOnError(logging.Handler):
    """The embedder logs an input that it cannot read and embeds the text "NULL" instead; this makes that an error."""

    def emit(self, record):
        raise RuntimeError(record.getMessage())


def load_embedder():
    root = Path(snapshot_download(MODEL))
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", root / "scripts" / "qwen3_vl_embedding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.logger.addHandler(RaiseOnError())
    embedder = module.Qwen3VLEmbedder(str(root), dtype=torch.bfloat16)
    # images are processed on the model's device (the same values as the default CPU backend, much faster)
    embedder.processor.image_processor = transformers.AutoImageProcessor.from_pretrained(root, backend="torchvision")
    embedder.processor.image_processor.device = embedder.model.device
    return embedder


def embed(embedder, inputs):
    return np.concatenate([embedder.process(inputs[i:i + BATCH]).float().cpu().numpy()
                           for i in range(0, len(inputs), BATCH)])


def decode_frames(path):
    """Frame times, images and duration of a video sampled at FPS."""
    decoder = VideoDecoder(str(path))
    count, fps = decoder.metadata.num_frames, decoder.metadata.average_fps
    indices = np.unique(np.round(np.arange(0, count / fps, 1 / FPS) * fps).astype(int))
    indices = indices[indices < count]
    images = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in decoder.get_frames_at(indices.tolist()).data]
    return indices / fps, images, count / fps


def features(records, videos_dir, output):
    output = Path(output)
    (output / "frames").mkdir(parents=True, exist_ok=True)
    embedder = load_embedder()
    if not (output / "queries.npz").exists():
        texts = embed(embedder, [{"text": r["fig_desc"], "instruction": INSTRUCTION} for r in records])
        np.savez(output / "queries.npz", desc_id=np.array([str(r["desc_id"]) for r in records]),
                 features=texts.astype(np.float16))
    videos = sorted({r["video"] for r in records})
    for n, video in enumerate(videos, 1):
        target = output / "frames" / f"{video}.npz"
        if not target.exists():
            times, images, duration = decode_frames(Path(videos_dir) / f"{video}.mp4")
            frames = embed(embedder, [{"image": image} for image in images])
            partial = target.with_suffix(".partial")  # a run stopped mid-write leaves no frame file to skip
            with open(partial, "wb") as file:
                np.savez(file, times=times.astype(np.float32), features=frames.astype(np.float16), duration=duration)
            partial.rename(target)
        print(f"{n}/{len(videos)} videos", end="\r", flush=True)
