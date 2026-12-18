"""Pin the official dataset and export one seeded demo per subtask."""
import collections
import json
import os
from pathlib import Path
import random

WORK = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(WORK / "hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main():
    from huggingface_hub import snapshot_download
    from datasets import load_dataset

    target = WORK / "results/understanding"
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "dataset_manifest.json"
    manifest = json.loads((WORK / "config/understanding.json").read_text())
    dataset_id = manifest["dataset_id"]
    revision = manifest["revision"]
    print(json.dumps(manifest, indent=2), flush=True)
    snapshot = Path(snapshot_download(dataset_id, repo_type="dataset", revision=revision))
    files = sorted(snapshot.rglob("*.parquet"))
    if not files:
        raise RuntimeError("No parquet files found; inspect dataset before proceeding")
    dataset = load_dataset("parquet", data_files=[str(f) for f in files], split="train")
    tasks = dataset["task"]
    counts = dict(collections.Counter(tasks))
    manifest.update({"snapshot_path": str(snapshot), "rows": len(dataset), "task_counts": counts, "columns": dataset.column_names, "features": str(dataset.features)})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    rng = random.Random(42)
    selected = [rng.choice([i for i, t in enumerate(tasks) if t == task]) for task in sorted(counts)]
    samples = []
    for i in selected:
        row = dataset[i]
        image = row.pop("image")
        image_path = target / f"sample_{i}.png"
        image.save(image_path)
        row.update({"dataset_index": i, "image_path": str(image_path)})
        samples.append(row)
    (target / "demo_samples.json").write_text(json.dumps({"seed":42, "samples":samples}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"rows":len(dataset), "task_counts":counts, "selected_indices":selected}, indent=2), flush=True)


if __name__ == "__main__":
    main()
