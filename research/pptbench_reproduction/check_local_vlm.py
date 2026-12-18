"""Download a pinned model snapshot, then run one local image smoke check."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time

WORK = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(WORK / "hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl-cache"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()

    if not args.download_only and (args.image is None or not args.image.is_file()):
        parser.error("provide an existing --image or use --download-only")
    from huggingface_hub import snapshot_download

    manifest = json.loads((WORK / "config/model.json").read_text())
    model_id = manifest["model_id"]
    revision = manifest["revision"]
    manifest_path = WORK / "results/model_snapshot.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Model: {model_id}, revision: {revision}", flush=True)
    model_path = snapshot_download(model_id, revision=revision, local_files_only=args.offline)
    manifest["snapshot_path"] = model_path
    manifest["versions"] = {
        name: importlib.metadata.version(name)
        for name in ("mlx-vlm", "mlx", "transformers", "huggingface-hub")
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Model snapshot ready.", flush=True)
    if args.download_only:
        return

    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template

    started = time.perf_counter()
    model, processor = load(model_path)
    load_seconds = time.perf_counter() - started
    prompt = "Read the four labeled task categories in this figure. Return exactly four short bullet points, one per category. Each bullet must contain its label and a description of its example in at most 12 words."
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    started = time.perf_counter()
    output = generate(model, processor, formatted, [str(args.image.resolve())], max_tokens=256, temperature=0.0, verbose=False)
    generation_seconds = time.perf_counter() - started
    answer = output.text if hasattr(output, "text") else str(output)
    result = {
        **manifest,
        "purpose": "Image-input smoke check only; not a benchmark score",
        "image": str(args.image.resolve()),
        "prompt": prompt,
        "max_tokens": 256,
        "temperature": 0.0,
        "model_load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
        "answer": answer,
    }
    (WORK / "results/local_vlm_smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(answer, flush=True)
    print(f"Load: {load_seconds:.2f}s; generation: {generation_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
