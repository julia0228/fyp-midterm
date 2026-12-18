# FYP 中期实验代码

本仓库收录项目的实验和分析脚本。PPTBench 与 SlideVQA 的官方代码和数据请从上游获取。两个 benchmark 共用固定版本的 Qwen3-VL-4B-Instruct 4-bit MLX 模型。

| 中期实验 | 对应脚本 |
| --- | --- |
| RQ1 · PPTBench 单页能力 | `research/pptbench_reproduction/` 中的 Understanding 数据准备、试跑和全量评测脚本。Detection 为补充 demo。 |
| RQ1–RQ2 · SlideVQA 输入策略 | `research/slidevqa_experiments/run_formal_pipeline.py` 对比 Full Deck（代码中为 Full20）和 Apple Vision OCR + BM25 RetrieveK（K=4）。覆盖率、配对统计和成本汇总使用独立脚本。 |
| RQ2–RQ3 · 证据依赖 | `oracle_followup.py` 使用标注证据页。 `run_evidence_deletion.py` 逐次删除一张标注页，`analyze_evidence_deletion.py` 汇总评分和按 deck 重采样的区间。 |
| 补充分析 | `output/midterm_20261212/` 中的开发集四页检索、检索错误分析和 Selector 单页诊断。 |

## 环境和上游

在 Apple Silicon macOS 上使用 Python 3.11 与 Xcode Command Line Tools。从仓库根目录执行：

```sh
python3.11 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -r requirements.txt

git clone https://github.com/Gastronomicluna/PPTBench-Eval.git research/pptbench_reproduction/PPTBench-Eval
git -C research/pptbench_reproduction/PPTBench-Eval checkout 03c9706f4dc8d4eac6852511fa02764b9675b03e

mkdir -p research/slidevqa_experiments/vendor
git clone https://github.com/nttmdlab-nlp/SlideVQA.git research/slidevqa_experiments/vendor/SlideVQA-main
python research/pptbench_reproduction/check_local_vlm.py --download-only
```

[PPTBench Understanding](https://huggingface.co/datasets/tyrionhuu/PPTBench-Understanding) 与 [PPTBench Detection](https://huggingface.co/datasets/tyrionhuu/PPTBench-Detection) 由准备脚本按固定 revision 获取。SlideVQA 的官方 GitHub 快照用测试标注和评分器的 SHA-256 校验。图像来自 [Hugging Face SlideVQA](https://huggingface.co/datasets/NTT-hil-insight/SlideVQA)，需用自己的账号接受数据访问条款并登录。运行生成的结果、缓存和数据默认写在对应实验目录下。

## PPTBench 本地评测

```sh
PPT=research/pptbench_reproduction
python "$PPT/prepare_understanding.py"
python "$PPT/run_understanding_demo.py"
python "$PPT/run_understanding_pilot.py"
python "$PPT/run_understanding_full.py" --prepare-only
python "$PPT/run_understanding_full.py"

# Detection demo
python "$PPT/prepare_detection.py"
python "$PPT/run_detection_demo.py"
```

如需检查本地图片输入，可给 `check_local_vlm.py` 传入 `--image PATH --offline`。

## SlideVQA 正式评测

```sh
SLIDE=research/slidevqa_experiments
PROTOCOL="$SLIDE/results/locked_protocol_v2_1.json"

mkdir -p "$SLIDE/bin"
swiftc "$SLIDE/vision_ocr.swift" -o "$SLIDE/bin/vision_ocr"
python "$SLIDE/verify_scoring.py"
python "$SLIDE/download_data.py" --split val
python "$SLIDE/export_images.py" --split val
python "$SLIDE/download_data.py" --split test
python "$SLIDE/export_images.py" --split test
python "$SLIDE/prepare.py"
python "$SLIDE/lock_protocol.py"

python "$SLIDE/run_formal_pipeline.py" --protocol "$PROTOCOL"
python "$SLIDE/retrieval_coverage.py"
python "$SLIDE/formal_cost_report.py"
python "$SLIDE/formal_result_tables.py"
```

`lock_protocol.py` 用当前路径、源码和图像审计生成运行配置。正式评测较耗时。如果推理中断且 OCR 与排序已经完成，确认原进程退出后用 `resume_formal_pipeline.py --protocol "$PROTOCOL"` 继续同一份运行。已写入的预测会被复用，曾开始但未提交结果的题计为失败。不同 macOS 版本的 Vision OCR 输出可能有差异。

## 标注证据与删页实验

在完成正式评测后执行：

```sh
python "$SLIDE/oracle_followup.py" dev
python "$SLIDE/oracle_followup.py" test
python "$SLIDE/prepare_followup.py"
python "$SLIDE/summarize_oracle_followup.py"
python "$SLIDE/run_evidence_deletion.py" --split test
python "$SLIDE/analyze_evidence_deletion.py" --split test
```

测试集包括 567 道多页标注题和 1,139 个删页输入。完整证据条件复用标注页实验的预测。分析先在同一道题内平均各删页变体，再跨题汇总。结果写到 `results/evidence_deletion_v1/test/statistics.json`。

## 补充分析

- 固定四页检索先执行 `python "$SLIDE/retrieve.py" --split dev --payloads pilot_payloads.json --output retrieval_dev_pilot_payloads.json`。随后在 `output/midterm_20261212/05_retrieval_dev/` 中依次运行 `ocr.py`、`choose.py`、`score_dev.py`，再运行相邻目录 `06_error_analysis/analyze.py`。需要完整 dev 图像，本轮的试跑排序用于核对四页方案的共同输入。
- Selector 分析使用原有人审资料。复跑需要完成版 `results/human_review.json`，从新的删页结果目录开始执行 `run_evidence_deletion.py --split both` 和 `analyze_evidence_deletion.py --split both`。在 `output/midterm_20261212/11_selector/` 中把 `SELECTOR_REVIEW_JSON` 指向原审阅导出，再依次执行 `prepare.py`、`freeze.py`、`score.py`。`freeze.py` 需要原始人工记录 `first.txt` 和 `second.txt`。这些人工记录和审阅导出在本地提供。
