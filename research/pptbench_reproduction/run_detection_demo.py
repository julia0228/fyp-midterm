"""Supervised MLX Detection demos with unmodified official formatting/scoring."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any,Dict,Literal,Optional,Union

from run_understanding_demo import WORK,REPO,module_from_file
from run_understanding_pilot import message,save,stop

OUT=WORK/"results/detection_demo_v1"
os.environ.setdefault("HF_HUB_OFFLINE","1")


def official_functions():
    from thefuzz import fuzz
    parser=module_from_file("official_json_parser",REPO/"src/shared/parse_answer.py")
    namespace={"json":json,"Any":Any,"Dict":Dict,"Literal":Literal,"Optional":Optional,"Union":Union,"parse_json_answer":parser.parse_json_answer,"fuzz":fuzz}
    files={
        "src/shared/utils.py":{"fuzzy_match"},
        "src/detection/format_answers.py":{"format_answer","format_content_extraction_answer","format_style_detection_answer","format_layout_detection_answer"},
        "src/detection/judge.py":{"judge_answer","compare_coordinate","exact_match"},
    }
    for filename,names in files.items():
        path=REPO/filename
        functions=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert {n.name for n in functions}==names
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),"exec"),namespace)
    return namespace


def worker():
    import mlx.core as mx
    from mlx_vlm import load,generate
    from mlx_vlm.prompt_utils import apply_chat_template
    official=official_functions()
    manifest=json.loads((OUT/"run_manifest.json").read_text())
    model,processor=load(manifest["model"]["snapshot_path"])
    print(json.dumps({"event":"ready"}),flush=True)
    for line in sys.stdin:
        index=json.loads(line)["index"]
        folder=OUT/"items"/str(index)
        sample=json.loads((folder/"sample.json").read_text())
        prompt=(folder/"prompt.txt").read_text()
        result={k:sample.get(k) for k in ("dataset_index","hash","file_hash","subcategory","task","description")}
        gt=sample["ground_truth"]
        try:gt=json.loads(gt) if isinstance(gt,str) else gt
        except (ValueError,TypeError):pass
        # Match original get_answers_detection label serialization before judging.
        gt=json.dumps(gt) if isinstance(gt,dict) else gt
        result["ground_truth"]=gt
        started=time.perf_counter();mx.reset_peak_memory()
        try:
            formatted=apply_chat_template(processor,model.config,prompt,num_images=1)
            output=generate(model,processor,formatted,[str(folder/"input.png")],temperature=0.0,max_tokens=512,verbose=False)
            result.update({"raw_answer":output.text,"prompt_tokens":output.prompt_tokens,"generation_tokens":output.generation_tokens,"finish_reason":output.finish_reason})
            try:
                json.loads(output.text)
                answer=official["format_answer"](output.text,sample["subcategory"])
                result.update({"answer":answer,"status":"ok","error":None})
            except Exception as error:
                result.update({"answer":None,"is_correct":False,"status":"parse_error","error":str(error)})
            if result["status"]=="ok":
                try:result["is_correct"]=bool(official["judge_answer"](sample["subcategory"],gt,result["answer"]))
                except Exception as error:
                    result.update({"is_correct":False,"status":"scoring_error","error":str(error)})
        except Exception as error:
            result.update({"answer":None,"is_correct":False,"status":"inference_error","error":str(error)})
        result.update({"elapsed_seconds":time.perf_counter()-started,"mlx_peak_memory_bytes":mx.get_peak_memory()})
        save(folder/"result.json",result);mx.clear_cache()
        print(json.dumps({"event":"result","index":index}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--worker",action="store_true");args=parser.parse_args()
    if args.worker:worker();return
    selection=json.loads((OUT/"selection.json").read_text())
    data=json.loads((OUT/"dataset_manifest.json").read_text())
    assert data["records"]==1200 and set(data["subcategory_counts"].values())=={400},"Review dataset counts before inference"
    model=json.loads((WORK/"results/model_snapshot.json").read_text())
    source_names=["src/detection/prompts.py","src/detection/format_answers.py","src/detection/judge.py","src/shared/utils.py","src/shared/parse_answer.py"]
    manifest={"model":model,"dataset_revision":data["revision"],"selected":selection["selected"],"seed":selection["seed"],
              "settings":{"image_max_edge":1280,"text_budget":8192,"max_tokens":512,"temperature":0.0,"cot":False,"timeout_seconds":180,"retries":0,"concurrency":1},
              "versions":{p:importlib.metadata.version(p) for p in ("mlx-vlm","mlx","thefuzz","rapidfuzz")},
              "code_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
              "official_source_sha256":{p:hashlib.sha256((REPO/p).read_bytes()).hexdigest() for p in source_names},
              "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "selection_sha256":hashlib.sha256((OUT/"selection.json").read_bytes()).hexdigest(),
              "adapter_notes":["Direct MLX Python adapter; official prompt, formatting and judge functions reused unchanged through isolated source-function loading.","Strict JSON validation before official parser; no eval fallback, no forced JSON decoding.","Content fuzzy threshold 0.9; style numeric/string equality; layout exact integer coordinate dictionary match, no IoU tolerance or coordinate rescaling.","Coordinates retain original structured-data units despite resized screenshots; these are not 1280-pixel screenshot coordinates.","Demo candidates restricted to valid inputs within text budget; three samples do not represent full Detection accuracy.","New scoring-only packages thefuzz 0.22.1 and rapidfuzz 3.14.6 installed after Understanding; original experiment dependency snapshot preserved."]}
    path=OUT/"run_manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError("Run configuration changed; preserve existing results and choose a new run")
    save(path,manifest)
    process=None
    try:
        with (OUT/"worker.log").open("a") as log:
            for choice in manifest["selected"]:
                index=choice["dataset_index"];folder=OUT/"items"/str(index)
                if (folder/"result.json").exists():continue
                if process is None or process.poll() is not None:
                    process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--worker"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                    if message(process,180,log)["event"]!="ready":raise RuntimeError("Worker startup failed")
                started=time.perf_counter()
                try:
                    process.stdin.write(json.dumps({"index":index})+"\n");process.stdin.flush()
                    response=message(process,180,log)
                    if response.get("index")!=index:raise RuntimeError("Unexpected response")
                except (TimeoutError,RuntimeError,BrokenPipeError) as error:
                    stop(process);process=None
                    if not (folder/"result.json").exists():
                        sample=json.loads((folder/"sample.json").read_text())
                        result={k:sample.get(k) for k in ("dataset_index","hash","file_hash","subcategory","task","description","ground_truth")}
                        result.update({"answer":None,"is_correct":False,"status":"timeout" if isinstance(error,TimeoutError) else "worker_error","error":str(error),"elapsed_seconds":time.perf_counter()-started})
                        save(folder/"result.json",result)
                result=json.loads((folder/"result.json").read_text())
                print(json.dumps(result,ensure_ascii=False),flush=True)
        rows=[json.loads((OUT/"items"/str(c["dataset_index"])/"result.json").read_text()) for c in manifest["selected"]]
        save(OUT/"results.json",rows)
        summary={"samples":len(rows),"correct":sum(r["is_correct"] for r in rows),"statuses":{r["subcategory"]:r["status"] for r in rows},"scope":"One fixed demo per subcategory, not full benchmark accuracy"}
        save(OUT/"summary.json",summary);print(json.dumps(summary,indent=2),flush=True)
    finally:stop(process)


if __name__=="__main__":main()
