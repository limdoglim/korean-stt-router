"""Local MLX adapter and JSONL command line interface for router.py."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import soundfile as sf

from router import MODES, policy


def read(path):
    if not isinstance(path, str) or not Path(path).is_file():
        raise ValueError("missing_file")
    with sf.SoundFile(path) as f:
        if f.format != "WAV" or f.samplerate != 16000 or f.channels != 1 or f.frames > 29 * 16000:
            raise ValueError("require_mono_16k_wav_max29s")
        samples = f.read(dtype="float32")
        if len(samples) != f.frames:
            raise ValueError("truncated_audio")
        return samples


def load(key, root):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TOKENIZERS_PARALLELISM="false")
    import mlx.core as mx

    folder = root / key
    if key == "whisper":
        import mlx_whisper
        from mlx_whisper.transcribe import ModelHolder

        model = ModelHolder.get_model(str(folder), mx.float16)
        mx.eval(model.parameters())

        def run(x):
            return mlx_whisper.transcribe(
                x, path_or_hf_repo=str(folder), language="ko", temperature=0.,
                condition_on_previous_text=False, word_timestamps=False, verbose=None
            )["text"]
    elif key == "team":
        import mlx.nn as nn
        from mlx_audio.stt.models.qwen3_asr import ModelConfig, Qwen3ASRModel

        config = ModelConfig.from_dict(json.loads((folder / "config.json").read_text()))
        model = Qwen3ASRModel(config)
        weights = mx.load(str(folder / "model.safetensors"))
        nn.quantize(model, group_size=64, bits=4,
                    class_predicate=lambda path, layer: path + ".scales" in weights)
        model.load_weights(list(weights.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
        model = Qwen3ASRModel.post_load_hook(model, folder)

        def run(x):
            return model.generate(x, language="Korean", temperature=0., max_tokens=96, verbose=False).text
    else:
        from mlx_audio.stt import load as mlx_load

        model = mlx_load(folder, strict=True)

        def run(x):
            return model.generate(x, language="ko", transcript_mode="verbatim",
                                  word_timestamps=False, max_tokens=96).text

    def infer(x):
        text = run(x)
        mx.synchronize()
        return text

    return infer


def worker(connection, key, root):
    try:
        fn = load(key, root)
        connection.send("ready")
        while True:
            x = connection.recv()
            if x is None:
                break
            connection.send(("ok", fn(x)))
    except Exception as exc:
        try:
            connection.send(("error", type(exc).__name__))
        except OSError:
            pass
    finally:
        connection.close()


class Pool:
    def __init__(self, mode, root, timeout=12, target=worker):
        self.keys = MODES[mode]
        self.root = root
        self.target = target
        self.timeout = timeout
        self.workers = {}

    def start(self, key):
        ctx = mp.get_context("spawn")
        client, child = ctx.Pipe()
        process = ctx.Process(target=self.target, args=(child, key, self.root), daemon=True)
        process.start()
        child.close()
        self.workers[key] = process, client
        try:
            if not client.poll(60):
                raise TimeoutError("startup")
            if client.recv() != "ready":
                raise RuntimeError("model_load_failed")
        except BaseException:
            self.stop(key)
            raise

    def stop(self, key, graceful=False):
        process, client = self.workers.pop(key)
        if graceful and process.is_alive():
            try:
                client.send(None)
                process.join(4)
            except OSError:
                pass
        client.close()
        if process.is_alive():
            process.terminate()
        process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)

    def __enter__(self):
        try:
            for key in self.keys:
                self.start(key)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        for key in list(self.workers):
            self.stop(key, graceful=True)

    def __exit__(self, *args):
        self.close()

    def __call__(self, key, x):
        if key not in self.workers:
            self.start(key)
        _, client = self.workers[key]
        try:
            client.send(x)
            if not client.poll(self.timeout):
                raise TimeoutError(key)
            status, text = client.recv()
            if status != "ok":
                raise RuntimeError("inference_failed")
            return text
        except Exception:
            self.stop(key)
            raise


def process(job, mode, pool):
    start = perf_counter()
    try:
        if not isinstance(job, dict):
            raise ValueError("invalid_job")
        hints = job.copy()
        x = read(hints.pop("file"))
        row = policy(mode, x, hints, pool)
    except Exception as exc:
        row = dict(text="", selected=None, errors={"input": type(exc).__name__},
                   review=["invalid_input"], calls=[], candidates={}, reasons=[])
    row["ms"] = (perf_counter() - start) * 1000
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--mode", choices=MODES, default="select")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=12)
    args = parser.parse_args()
    if not 0 < args.timeout <= 60:
        parser.error("timeout must be in (0, 60]")
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    if not isinstance(jobs, list) or not jobs:
        parser.error("expected a nonempty list")
    for key in MODES[args.mode]:
        filename = "weights.safetensors" if key == "whisper" else "model.safetensors"
        if not (args.weights / key / filename).is_file():
            parser.error(f"missing {key}/{filename}")
    failed = False
    with Pool(args.mode, args.weights.resolve(), args.timeout) as pool:
        for i, job in enumerate(jobs):
            result = process(job, args.mode, pool)
            print(json.dumps(dict(index=i, **result), ensure_ascii=False), flush=True)
            failed |= bool(result["errors"])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
