"""Fixed, resumable stratified pilot with a supervised MLX worker process."""
import argparse
import ast
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import select
import subprocess
import sys
import time
from typing import Optional

from run_understanding_demo import WORK, REPO, module_from_file

os.environ.setdefault("HF_HUB_OFFLINE", "1")
SETTINGS = {"seed":20261103,"per_task":15,"temperature":0.0,"max_tokens":512,
            "image_max_edge":1280,"timeout_seconds":180,"worker_startup_timeout_seconds":180,
            "retries":0,"concurrency":1,"openqa":False,"cot":False,
            "input":"image + full structured JSON + question + options",
            "failure_scoring":"All designated items in denominator; errors count as incorrect. Pending items reported separately.",
            "parser":"strict JSON validation then official parse_json_answer; no eval fallback",
            "image_resize":"Pillow LANCZOS, preserve aspect ratio, no upscaling"}


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def worker(run):
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    prompts = module_from_file("official_prompts", REPO / "src/understanding/prompts.py")
    parser = module_from_file("official_parser", REPO / "src/shared/parse_answer.py")
    source = REPO / "src/understanding/judge.py"
    fn = next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="judge_answer")
    namespace = {"Optional":Optional}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec"),namespace)
    manifest = json.loads((run / "manifest.json").read_text())
    model, processor = load(manifest["model"]["snapshot_path"])
    print(json.dumps({"event":"ready"}),flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        folder = run / "items" / str(job["index"])
        row = json.loads((folder / "sample.json").read_text())
        prompt = (folder / "prompt.txt").read_text()
        started = time.perf_counter()
        mx.reset_peak_memory()
        result = {k:row[k] for k in ("dataset_index","hash","file_hash","task","question","options","ground_truth")}
        try:
            formatted = apply_chat_template(processor,model.config,prompt,num_images=1)
            output = generate(model,processor,formatted,[str(folder / "input.png")],max_tokens=512,temperature=0.0,verbose=False)
            result.update({"raw_answer":output.text,"prompt_tokens":output.prompt_tokens,"generation_tokens":output.generation_tokens,"finish_reason":output.finish_reason})
            try:
                json.loads(output.text)
                answer = parser.parse_json_answer(output.text)["answer"]
                if not isinstance(answer,str) or answer.strip().upper() not in {"A","B","C","D"}:
                    raise ValueError("answer must be an option letter")
                result.update({"answer":answer,"is_correct":namespace["judge_answer"](row["ground_truth"],answer),"status":"ok","error":None})
            except (ValueError,TypeError,KeyError) as error:
                result.update({"answer":None,"is_correct":False,"status":"parse_error","error":str(error)})
        except Exception as error:
            result.update({"answer":None,"is_correct":False,"status":"inference_error","error":str(error)})
        result.update({"elapsed_seconds":time.perf_counter()-started,"mlx_peak_memory_bytes":mx.get_peak_memory()})
        save(folder / "result.json",result)
        mx.clear_cache()
        print(json.dumps({"event":"result","index":job["index"]}),flush=True)


def prepare(run):
    from PIL import Image
    from datasets import load_dataset
    model = json.loads((WORK / "results/model_snapshot.json").read_text())
    data = json.loads((WORK / "results/understanding/dataset_manifest.json").read_text())
    dataset = load_dataset("parquet",data_files=[str(p) for p in sorted(Path(data["snapshot_path"]).rglob("*.parquet"))],split="train")
    tasks = dataset["task"]
    rng = random.Random(SETTINGS["seed"])
    # Keep this pilot disjoint from the three development demos.
    excluded = {r["dataset_index"] for r in json.loads((WORK / "results/understanding/demo_samples.json").read_text())["samples"]}
    groups = {task:rng.sample([i for i,t in enumerate(tasks) if t==task and i not in excluded],15) for task in sorted(set(tasks))}
    selected = [groups[task][n] for n in range(15) for task in sorted(groups)]
    sources = [REPO / p for p in ("src/understanding/prompts.py","src/shared/parse_answer.py","src/understanding/judge.py")]
    manifest = {"settings":SETTINGS,"model":model,"dataset_revision":data["revision"],"dataset_counts":data["task_counts"],
                "sample_indices":selected,"excluded_demo_indices":sorted(excluded),"sample_counts":{k:len(v) for k,v in groups.items()},
                "code_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
                "source_sha256":{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scope":"45-item balanced pilot, not full dataset accuracy; same MLX adapter limitations as the demo report"}
    existing = run / "manifest.json"
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise RuntimeError("Run configuration changed. Use a new run directory.")
    save(existing,manifest)
    prompts = module_from_file("official_prompts",sources[0])
    for index in selected:
        folder = run / "items" / str(index)
        folder.mkdir(parents=True,exist_ok=True)
        if (folder / "sample.json").exists():
            continue
        row = dataset[index]
        image = row.pop("image").convert("RGB")
        original_size = image.size
        image.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        image.save(folder / "input.png")
        row.update({"dataset_index":index,"original_image_size":original_size,"input_image_size":image.size})
        slide = json.loads(row["json_content"]) if isinstance(row["json_content"],str) else row["json_content"]
        (folder / "prompt.txt").write_text(prompts.build_prompt(row["question"],row["options"],slide))
        save(folder / "sample.json",row)
    return manifest


def summarize(run, manifest):
    rows = [json.loads(p.read_text()) for i in manifest["sample_indices"] if (p:=run / "items" / str(i) / "result.json").exists()]
    groups = {}
    for task,total in manifest["sample_counts"].items():
        subset = [r for r in rows if r["task"]==task]
        correct = sum(r["is_correct"] for r in subset)
        groups[task] = {"designated":total,"completed":len(subset),"correct":correct,"accuracy":correct/total if len(subset)==total else None}
    summary = {"designated":len(manifest["sample_indices"]),"completed":len(rows),"pending":len(manifest["sample_indices"])-len(rows),
               "correct":sum(r["is_correct"] for r in rows),"accuracy":sum(r["is_correct"] for r in rows)/len(rows) if len(rows)==len(manifest["sample_indices"]) else None,
               "status_counts":dict(collections.Counter(r["status"] for r in rows)),"per_task":groups,
               "total_item_seconds":sum(r["elapsed_seconds"] for r in rows),"scope":manifest["scope"]}
    save(run / "summary.json",summary)
    keys=["dataset_index","task","answer","ground_truth","is_correct","status","elapsed_seconds","prompt_tokens","generation_tokens","raw_answer","error"]
    with (run / "results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    return summary


def message(process, timeout, log):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        ready,_,_=select.select([process.stdout],[],[],max(0,deadline-time.monotonic()))
        if not ready:
            raise TimeoutError("Worker response exceeded fixed timeout")
        line=process.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker exited: {process.poll()}")
        log.write(line);log.flush()
        try:
            data=json.loads(line)
            if isinstance(data,dict) and data.get("event") in {"ready","result"}:
                return data
        except ValueError:
            pass
    raise TimeoutError("Worker response exceeded fixed timeout")


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=5)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--run-dir",type=Path,default=WORK / "results/understanding_pilot45")
    args=parser.parse_args()
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker(run);return
    lock=run / ".running.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    process=None
    try:
        manifest=prepare(run)
        summary=summarize(run,manifest)
        print(json.dumps({"event":"prepared",**summary}),flush=True)
        with (run / "worker.log").open("a") as log:
            for index in manifest["sample_indices"]:
                folder=run / "items" / str(index)
                if (folder / "result.json").exists():
                    continue
                if process is None or process.poll() is not None:
                    process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--worker","--run-dir",str(run)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                    if message(process,180,log)["event"]!="ready":
                        raise RuntimeError("Worker failed to initialize")
                started=time.perf_counter()
                process.stdin.write(json.dumps({"index":index})+"\n");process.stdin.flush()
                try:
                    response=message(process,180,log)
                    if response.get("index")!=index or response["event"]!="result":
                        raise RuntimeError("Unexpected worker response")
                except (TimeoutError,RuntimeError) as error:
                    stop(process);process=None
                    if not (folder / "result.json").exists():
                        sample=json.loads((folder / "sample.json").read_text())
                        result={k:sample[k] for k in ("dataset_index","hash","file_hash","task","question","options","ground_truth")}
                        result.update({"answer":None,"is_correct":False,"status":"timeout" if isinstance(error,TimeoutError) else "worker_error","error":str(error),"elapsed_seconds":time.perf_counter()-started})
                        save(folder / "result.json",result)
                summary=summarize(run,manifest)
                result=json.loads((folder / "result.json").read_text())
                print(json.dumps({"completed":summary["completed"],"total":45,"index":index,"task":result["task"],"answer":result["answer"],"ground_truth":result["ground_truth"],"correct":result["is_correct"],"status":result["status"],"seconds":round(result["elapsed_seconds"],2)}),flush=True)
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        stop(process)
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    main()
