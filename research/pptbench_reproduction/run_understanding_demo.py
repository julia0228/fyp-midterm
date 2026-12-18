"""Run seeded official MCQ demos through a local MLX inference adapter."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Optional

WORK = Path(__file__).resolve().parent
REPO = WORK / "PPTBench-Eval"
OUT = WORK / "results/understanding"
os.environ.setdefault("HF_HOME", str(WORK / "hf-cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl-cache"))


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import mlx.core as mx
    from PIL import Image
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt_file = REPO / "src/understanding/prompts.py"
    parser_file = REPO / "src/shared/parse_answer.py"
    judge_file = REPO / "src/understanding/judge.py"
    prompts = module_from_file("official_prompts", prompt_file)
    parser = module_from_file("official_parser", parser_file)
    # Load the exact official matching function without initializing external clients.
    tree = ast.parse(judge_file.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "judge_answer")
    namespace = {"Optional": Optional}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(judge_file), "exec"), namespace)
    judge_answer = namespace["judge_answer"]

    samples = json.loads((OUT / "demo_samples.json").read_text())["samples"]
    model_manifest = json.loads((WORK / "results/model_snapshot.json").read_text())
    dataset_manifest = json.loads((OUT / "dataset_manifest.json").read_text())
    started = time.perf_counter()
    model, processor = load(model_manifest["snapshot_path"])
    load_seconds = time.perf_counter() - started
    run_manifest = {
        "model": model_manifest,
        "dataset_revision": dataset_manifest["revision"],
        "code_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "official_source_sha256": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (prompt_file, parser_file, judge_file)},
        "settings": {"temperature":0.0, "max_tokens":512, "image_max_edge":1280, "image_resampling":"Pillow LANCZOS, aspect ratio preserved, no upscaling", "openqa_mode":False, "cot":prompts.CoT, "input":"screenshot + full structured JSON + question + options", "concurrency":1, "retries":0},
        "adapter_differences": [
            "Direct MLX Python inference instead of the original external API/Ollama runner.",
            "Original MCQ prompt and matching function reused; original output JSON parser called only after strict JSON validation. Invalid JSON is recorded as a parse error, without the upstream eval fallback.",
            "No heuristic 8000-token input truncation; full official prompt is saved. MLX model image preprocessing and chat template are used.",
            "JSON requested by the official prompt; no forced JSON decoding. No per-item wall-clock timeout for this supervised three-item demo.",
            "4-bit Qwen3-VL-4B is an additional baseline, not a model from the paper's original result table.",
            "Screenshots are reduced to a maximum edge of 1280 pixels; an original-resolution attempt was stopped during severe system memory pressure before any answer returned. Output budget is 512 rather than the upstream runner's 8196 tokens.",
        ],
        "model_load_seconds":load_seconds,
        "sample_indices":[r["dataset_index"] for r in samples],
    }
    (OUT / "demo_run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n")
    results = []
    for row in samples:
        index = row["dataset_index"]
        slide_json = json.loads(row["json_content"]) if isinstance(row["json_content"], str) else row["json_content"]
        prompt = prompts.build_prompt(question=row["question"], options=row["options"], slide_json=slide_json)
        (OUT / f"sample_{index}_prompt.txt").write_text(prompt)
        formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
        result = {"dataset_index":index, "hash":row["hash"], "file_hash":row["file_hash"], "task":row["task"], "question":row["question"], "options":row["options"], "ground_truth":row["ground_truth"], "image_path":row["image_path"], "prompt_path":str(OUT / f"sample_{index}_prompt.txt"), "prompt_characters":len(prompt)}
        image = Image.open(row["image_path"]).convert("RGB")
        original_size = image.size
        image.thumbnail((1280,1280), Image.Resampling.LANCZOS)
        input_image = OUT / f"sample_{index}_input1280.png"
        image.save(input_image)
        result.update({"original_image_size":original_size, "input_image_size":image.size, "input_image_path":str(input_image)})
        print(f"Running {index}: {row['task']} ({len(prompt)} prompt characters)", flush=True)
        started = time.perf_counter()
        try:
            output = generate(model, processor, formatted, [str(input_image)], max_tokens=512, temperature=0.0, verbose=False)
            raw = output.text
            result.update({"raw_answer":raw, "generation_tokens":output.generation_tokens, "prompt_tokens":output.prompt_tokens, "finish_reason":output.finish_reason})
            try:
                json.loads(raw)  # Never execute model output through upstream eval fallback.
                answer = parser.parse_json_answer(raw)["answer"]
                if not isinstance(answer, str) or answer.strip().upper() not in {"A","B","C","D"}:
                    raise ValueError("answer must be an option letter")
                result.update({"answer":answer, "is_correct":judge_answer(row["ground_truth"], answer), "status":"ok", "error":None})
            except (ValueError, TypeError, KeyError) as error:
                result.update({"answer":None, "is_correct":False, "status":"parse_error", "error":str(error)})
        except Exception as error:
            result.update({"answer":None, "is_correct":False, "status":"inference_error", "error":str(error)})
        result.update({"generation_seconds":time.perf_counter()-started, "mlx_peak_memory_bytes":mx.get_peak_memory()})
        results.append(result)
        (OUT / f"sample_{index}_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        (OUT / "demo_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k:result[k] for k in ("dataset_index","answer","ground_truth","is_correct","status","generation_seconds")}), flush=True)
    summary = {"samples":len(results), "correct":sum(r["is_correct"] for r in results), "accuracy":sum(r["is_correct"] for r in results)/len(results), "parse_errors":sum(r["status"]=="parse_error" for r in results), "inference_errors":sum(r["status"]=="inference_error" for r in results), "scope":"Three seeded demos, not a full-benchmark score"}
    (OUT / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
