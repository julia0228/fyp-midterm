"""Pin Detection data, inspect schema, and select one seeded demo per category."""
import collections
import io
import json
import os
from pathlib import Path
import random

WORK=Path(__file__).resolve().parent
OUT=WORK/"results/detection_demo_v1"
os.environ.setdefault("HF_HOME",str(WORK/"hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET","1")


def main():
    from huggingface_hub import snapshot_download
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"dataset_manifest.json"
    manifest = json.loads((WORK / "config/detection.json").read_text())
    name = manifest["dataset_id"]
    print(json.dumps(manifest,indent=2),flush=True)
    snapshot=Path(snapshot_download(name,repo_type="dataset",revision=manifest["revision"]))
    import pyarrow.parquet as pq
    from PIL import Image
    from tokenizers import Tokenizer
    from run_understanding_demo import module_from_file,REPO
    import pyarrow as pa
    files=sorted(snapshot.rglob("*.parquet"))
    columns=[c for c in pq.read_schema(files[0]).names if c!="image"]
    records=pa.concat_tables([pq.read_table(file,columns=columns) for file in files]).to_pylist()
    manifest.pop("parquet_path",None)
    manifest.update({"snapshot_path":str(snapshot),"parquet_paths":[str(f) for f in files],"records":len(records),"columns":[*columns,"image"],"subcategory_counts":dict(collections.Counter(r["subcategory"] for r in records)),"task_counts":dict(collections.Counter(r["task"] for r in records))})
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    prompts=module_from_file("detection_prompts",REPO/"src/detection/prompts.py")
    model=json.loads((WORK/"results/model_snapshot.json").read_text())
    tokenizer=Tokenizer.from_file(str(Path(model["snapshot_path"])/"tokenizer.json"))
    rng=random.Random(20261104)
    selected=[];excluded=[]
    for category in sorted(manifest["subcategory_counts"]):
        candidates=[]
        for i,row in enumerate(records):
            if row["subcategory"]!=category:continue
            try:
                if not row.get("description") or row.get("ground_truth") is None:raise ValueError("missing query or label")
                slide=json.loads(row["json_data"]) if isinstance(row["json_data"],str) else row["json_data"]
                prompt=prompts.build_prompt(query=row["description"],slide_json=slide,subcategory=category)
                tokens=len(tokenizer.encode(prompt).ids)
                if tokens>8192:raise ValueError("text budget exceeded")
                candidates.append((i,prompt,tokens))
            except (ValueError,TypeError,KeyError) as error:
                excluded.append({"dataset_index":i,"reason":str(error)})
        if not candidates:raise RuntimeError(f"No valid candidates: {category}")
        index,prompt,tokens=rng.choice(candidates)
        selected.append({"dataset_index":index,"subcategory":category,"text_tokens":tokens,"eligible_pool_size":len(candidates)})
        folder=OUT/"items"/str(index);folder.mkdir(parents=True,exist_ok=True)
        row={**records[index],"dataset_index":index}
        (folder/"sample.json").write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n")
        (folder/"prompt.txt").write_text(prompt)
    images=pa.concat_tables([pq.read_table(file,columns=["image"]) for file in files])["image"]
    for choice in selected:
        folder=OUT/"items"/str(choice["dataset_index"])
        blob=images[choice["dataset_index"]].as_py()
        with Image.open(io.BytesIO(blob["bytes"])) as raw:image=raw.convert("RGB")
        original=image.size;image.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        image.save(folder/"input.png")
        (folder/"image_metadata.json").write_text(json.dumps({"original_size":original,"input_size":image.size})+"\n")
    (OUT/"selection.json").write_text(json.dumps({"seed":20261104,"rule":"one random sample per subcategory among valid inputs within 8192 text tokens; no selection by model outcome or label value","selected":selected,"excluded":excluded},indent=2)+"\n")
    print(json.dumps({"records":len(records),"subcategory_counts":manifest["subcategory_counts"],"selected":selected,"excluded_count":len(excluded)},indent=2),flush=True)


if __name__=="__main__":main()
