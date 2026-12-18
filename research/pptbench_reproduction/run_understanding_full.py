"""Preflight and resumable full Understanding evaluation under fixed Mac limits."""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_understanding_pilot import WORK, REPO, module_from_file, save, worker, message, stop

RUN = WORK / "results/understanding_full_text8192"
SETTINGS = {"temperature":0.0,"max_tokens":512,"image_max_edge":1280,
            "text_prompt_token_limit":8192,"token_limit_scope":"plain official prompt only; excludes chat template and image tokens",
            "overflow_policy":"do not truncate; resource_limit, counted incorrect among valid items",
            "invalid_policy":"preserve and list; exclude from valid-item accuracy; also report raw-record denominator",
            "timeout_seconds":180,"worker_startup_timeout_seconds":180,"retries":0,"concurrency":1,
            "openqa":False,"cot":False,"input":"image + full JSON + question + options",
            "image_resize":"Pillow LANCZOS; aspect ratio preserved; maximum edge 1280; no upscaling",
            "parser":"strict JSON validation then official parser; no eval fallback",
            "selection":"all original records, interleaved by task; no pilot results reused"}


def prepare(run):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    model=json.loads((WORK / "results/model_snapshot.json").read_text())
    data=json.loads((WORK / "results/understanding/dataset_manifest.json").read_text())
    parquet=next(Path(data["snapshot_path"]).rglob("*.parquet"))
    columns=[c for c in data["columns"] if c!="image"]
    records=pq.read_table(parquet,columns=columns).to_pylist()
    tokenizer=Tokenizer.from_file(str(Path(model["snapshot_path"])/"tokenizer.json"))
    prompts=module_from_file("official_prompts",REPO/"src/understanding/prompts.py")
    grouped=collections.defaultdict(list)
    for i,row in enumerate(records):grouped[row["task"]].append(i)
    selected=[grouped[t][n] for n in range(max(map(len,grouped.values()))) for t in sorted(grouped) if n<len(grouped[t])]
    sources=[REPO/p for p in ("src/understanding/prompts.py","src/shared/parse_answer.py","src/understanding/judge.py")]
    manifest={"settings":SETTINGS,"model":model,"dataset_revision":data["revision"],"parquet_path":str(parquet),
              "sample_indices":selected,"sample_counts":{t:len(v) for t,v in grouped.items()},
              "code_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
              "source_sha256":{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "shared_runner_sha256":hashlib.sha256((WORK/"run_understanding_pilot.py").read_bytes()).hexdigest(),
              "scope":"Full official Understanding records under declared Mac resource limits; not exact paper settings"}
    existing=run/"manifest.json"
    if existing.exists() and json.loads(existing.read_text())!=manifest:
        raise RuntimeError("Configuration or code changed; use a new run directory")
    save(existing,manifest)
    audit=[]
    for index in selected:
        row=records[index];folder=run/"items"/str(index);folder.mkdir(parents=True,exist_ok=True)
        reasons=[]
        try:
            options=json.loads(row["options"]) if isinstance(row["options"],str) else row["options"]
            if row["ground_truth"] not in {"A","B","C","D"}:reasons.append("missing or invalid ground_truth")
            if not isinstance(row["question"],str) or not row["question"].strip():reasons.append("missing question")
            if not isinstance(options,dict) or set(options)!={"A","B","C","D"} or any(not isinstance(v,str) or not v.strip() for v in options.values()):reasons.append("missing or invalid options")
            slide=json.loads(row["json_content"]) if isinstance(row["json_content"],str) else row["json_content"]
            if not isinstance(slide,(dict,list)):reasons.append("invalid slide JSON")
        except (ValueError,TypeError) as error:
            reasons.append(str(error))
        sample={**row,"dataset_index":index}
        save(folder/"sample.json",sample)
        base={k:sample[k] for k in ("dataset_index","hash","file_hash","task","question","options","ground_truth")}
        if reasons:
            audit.append({"dataset_index":index,"task":row["task"],"status":"invalid_data","reasons":reasons})
            if not (folder/"result.json").exists():
                save(folder/"result.json",{**base,"answer":None,"is_correct":False,"status":"invalid_data","error":"; ".join(reasons),"elapsed_seconds":0})
            continue
        prompt=prompts.build_prompt(row["question"],options,slide)
        (folder/"prompt.txt").write_text(prompt)
        tokens=len(tokenizer.encode(prompt).ids)
        status="resource_limit" if tokens>8192 else "eligible"
        audit.append({"dataset_index":index,"task":row["task"],"status":status,"text_tokens":tokens,"prompt_characters":len(prompt)})
        if status=="resource_limit" and not (folder/"result.json").exists():
            save(folder/"result.json",{**base,"answer":None,"is_correct":False,"status":"resource_limit","error":f"Plain prompt has {tokens} tokens, exceeds fixed 8192-token text budget; no truncation or inference", "text_tokens":tokens,"elapsed_seconds":0})
    save(run/"preflight.json",{"records":len(records),"status_counts":dict(collections.Counter(r["status"] for r in audit)),"items":audit})
    return manifest


def summarize(run,manifest,results,write_csv=False):
    rows=list(results.values())
    invalid=[r for r in rows if r["status"]=="invalid_data"]
    designated=len(manifest["sample_indices"])
    valid_total=designated-len(invalid)
    correct=sum(r["is_correct"] for r in rows)
    complete=len(rows)==designated
    groups={}
    for task,total in manifest["sample_counts"].items():
        subset=[r for r in rows if r["task"]==task]
        missing=sum(r["status"]=="invalid_data" for r in subset)
        groups[task]={"raw_records":total,"valid_records":total-missing,"processed":len(subset),"correct":sum(r["is_correct"] for r in subset),"valid_accuracy":sum(r["is_correct"] for r in subset)/(total-missing) if len(subset)==total and total>missing else None}
    summary={"raw_records":designated,"valid_records":valid_total,"processed_records":len(rows),"pending":designated-len(rows),"correct":correct,
             "valid_accuracy":correct/valid_total if complete and valid_total else None,"raw_record_accuracy":correct/designated if complete else None,
             "status_counts":dict(collections.Counter(r["status"] for r in rows)),"per_task":groups,
             "total_item_seconds":sum(r["elapsed_seconds"] for r in rows),"scope":manifest["scope"],"complete":complete}
    save(run/"summary.json",summary)
    if write_csv:
        with (run/"results.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["dataset_index","task","answer","ground_truth","is_correct","status","elapsed_seconds","prompt_tokens","generation_tokens","raw_answer","error"],extrasaction="ignore")
            writer.writeheader();writer.writerows(results[i] for i in manifest["sample_indices"] if i in results)
    lines=["# Understanding 全量评测进度","",f"- 已处理：{len(rows)}/{designated}；待处理：{designated-len(rows)}。",f"- 有效记录：{valid_total}；数据无效记录：{len(invalid)}。",f"- 当前正确：{correct}。未完成时不发布最终正确率。","- 状态：`"+json.dumps(summary["status_counts"],ensure_ascii=False)+"`。","","## 固定协议","","Qwen3-VL-4B-Instruct MLX 4-bit；M4 24GB；截图最长边 1280；完整 JSON；普通选择题；温度 0；输出上限 512；文本预算 8192 token（图片及聊天模板另算）；每题 180 秒；零自动重试。","","超文本预算不截断、不推理，计资源限制失败并纳入有效题目分母；无效原始记录保留，并分别报告有效题目与全部原始记录分母。此前调试和试测的结果不复用。","","这不是论文原始设置的严格复现；本次新增文本资源预算，与 45 题试测配置不同。"]
    if complete:
        lines.extend(["","## 最终结果","",f"- 有效题目正确率：{correct}/{valid_total}（{correct/valid_total:.2%}）。",f"- 全部原始记录分母：{correct}/{designated}（{correct/designated:.2%}）；无效记录在此口径中为零。","","| 任务 | 正确 / 有效题数 | 有效题目正确率 |","| --- | --- | --- |"])
        for task,g in groups.items():lines.append(f"| {task} | {g['correct']} / {g['valid_records']} | {g['valid_accuracy']:.2%} |")
    (run/"PROGRESS.md").write_text("\n".join(lines)+"\n")
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.worker:worker(RUN);return
    lock=RUN/".running.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    process=None
    try:
        manifest=prepare(RUN)
        results={i:json.loads(p.read_text()) for i in manifest["sample_indices"] if (p:=RUN/"items"/str(i)/"result.json").exists()}
        summary=summarize(RUN,manifest,results,True)
        print(json.dumps({"event":"prepared",**{k:summary[k] for k in ("raw_records","valid_records","processed_records","pending","status_counts")}}),flush=True)
        if args.prepare_only:return
        import pyarrow.parquet as pq
        from PIL import Image
        images=pq.read_table(manifest["parquet_path"],columns=["image"])["image"]
        with (RUN/"worker.log").open("a") as log:
            for index in manifest["sample_indices"]:
                if index in results:continue
                folder=RUN/"items"/str(index)
                image_data=images[index].as_py()
                with Image.open(io.BytesIO(image_data["bytes"])) as source:
                    image=source.convert("RGB")
                original=image.size;image.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                image.save(folder/"input.png")
                save(folder/"image_metadata.json",{"original_size":original,"input_size":image.size})
                image.close()
                if process is None or process.poll() is not None:
                    process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--worker"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                    if message(process,180,log)["event"]!="ready":raise RuntimeError("Worker startup failed")
                started=time.perf_counter()
                try:
                    process.stdin.write(json.dumps({"index":index})+"\n");process.stdin.flush()
                    response=message(process,180,log)
                    if response.get("index")!=index or response["event"]!="result":raise RuntimeError("Unexpected worker response")
                except (TimeoutError,RuntimeError,BrokenPipeError) as error:
                    stop(process);process=None
                    if not (folder/"result.json").exists():
                        sample=json.loads((folder/"sample.json").read_text())
                        result={k:sample[k] for k in ("dataset_index","hash","file_hash","task","question","options","ground_truth")}
                        result.update({"answer":None,"is_correct":False,"status":"timeout" if isinstance(error,TimeoutError) else "worker_error","error":str(error),"elapsed_seconds":time.perf_counter()-started})
                        save(folder/"result.json",result)
                results[index]=json.loads((folder/"result.json").read_text())
                summary=summarize(RUN,manifest,results,len(results)%25==0)
                print(json.dumps({"processed":len(results),"total":1039,"index":index,"status":results[index]["status"],"correct_so_far":summary["correct"],"pending":summary["pending"]}),flush=True)
        summary=summarize(RUN,manifest,results,True)
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        stop(process)
        lock.unlink(missing_ok=True)


if __name__=="__main__":main()
