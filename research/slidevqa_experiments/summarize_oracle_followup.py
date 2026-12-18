"""Verify the committed Oracle run and build the follow-up comparison."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import subprocess
import sys

from formal_cost_report import distribution, observed_costs
from oracle_followup import OUTPUT, PROTOCOL, PROMPT, digest, load, prepare, validate_result, write
from prepare import RESULTS, WORK
from prepare_followup import CONDITIONS
from score import keyed, read, score

ORACLE = 'OracleAnnotated'
ARMS = (*CONDITIONS, ORACLE)
RUN = OUTPUT / 'oracle_test'
SEED = 20261202
REPLICATES = 2000
COST_FIELDS = ('end_to_end_seconds', 'model_load_seconds', 'preprocess_seconds',
               'answer_generation_seconds', 'input_tokens', 'visual_tokens',
               'generation_tokens', 'mlx_peak_memory_bytes', 'model_calls')


def verify_worker_trace(folder, job, prediction, manifest):
    pages = job['selected_pages']
    content = []
    for page in pages:
        content.extend([{'type': 'text', 'text': f'\nORIGINAL_PAGE_ID={page}\n'}, {'type': 'image'}])
    question = PROMPT.format(pages=', '.join(map(str, pages))) + job['question']
    content.append({'type': 'text', 'text': question})
    assert load(folder / 'message.json') == {'role': 'user', 'content': content}
    prompt = (folder / 'prompt.txt').read_text()
    marker = '<|image_pad|>'
    assert prompt.count(marker) == len(pages)
    cursor = 0
    for page in pages:
        label_end = prompt.index(f'ORIGINAL_PAGE_ID={page}\n', cursor)
        cursor = prompt.index(marker, label_end) + len(marker)
    raw = load(folder / 'worker_result.json')
    assert all(prediction[key] == value for key, value in raw.items())
    assert len(list(folder.glob('page-*.png'))) == len(pages)
    assert prediction['input_tokens'] + manifest['max_tokens'] <= manifest['total_token_limit']


def verify_run(split):
    labels, jobs, selection, manifest = prepare(split)
    run = OUTPUT / f'oracle_{split}'
    assert load(run / 'labels.json') == labels
    assert load(run / 'manifest.json') == manifest
    assert load(OUTPUT / ('oracle_selection.json' if split == 'test' else 'oracle_dev_selection.json')) == selection
    hashes = load(run / 'result_hashes.json')
    summary = load(run / 'summary.json')
    predictions = read(run / 'predictions.json')
    truth = keyed(labels)
    assert set(keyed(predictions)) == set(hashes) == set(truth)
    assert {item.name for item in (run / 'items').iterdir()} == set(truth)
    cfg_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    for job, prediction in zip(jobs, predictions, strict=True):
        q = str(job['qa_id'])
        folder = run / 'items' / q
        assert load(folder / 'payload.json') == job
        assert set(job) == {'qa_id', 'deck_name', 'question', 'selected_pages', 'images'}
        attempt = load(folder / 'attempt.json')
        assert attempt['attempt_number'] == 1 and attempt['config_hash'] == cfg_hash
        result = folder / 'result.json'
        assert digest(result) == hashes[q] and load(result) == prediction
        validate_result(prediction, job, cfg_hash, manifest)
        if prediction['status'] in ('ok', 'parse_error'):
            verify_worker_trace(folder, job, prediction, manifest)
    progress = {'complete': True, 'target': len(labels), 'completed': len(labels),
                'status_counts': dict(Counter(row['status'] for row in predictions))}
    assert load(run / 'progress.json') == progress
    assert all(summary[k] == v for k, v in progress.items())
    assert summary['manifest'] == manifest and summary['metrics'] == score(labels, predictions)
    if split == 'dev':
        assert summary['dev_binding_and_tokens_verified']
        assert all(row['status'] in ('ok', 'parse_error') for row in predictions)
    return labels, predictions, summary


def references(labels):
    protocol = load(PROTOCOL)
    selection_hash = digest(OUTPUT / 'oracle_selection.json')
    baseline = load(OUTPUT / 'baseline_diagnostics.json')
    for name, expected in baseline['source_sha256'].items():
        assert digest(RESULTS / name) == expected, name
    for con in CONDITIONS:
        origin = RESULTS / protocol['run_names'][con] / 'predictions.json'
        copy = OUTPUT / f'oracle_reference_{con}/predictions.json'
        provenance = load(copy.parent / 'provenance.json')
        assert provenance == {'split': 'test', 'qa_count': len(labels), 'selection_sha256': selection_hash,
                              'source': str(origin), 'source_sha256': digest(origin), 'copy_sha256': digest(copy)}
        assert copy.stat().st_mode & 0o222 == 0, copy
        full = keyed(read(origin))
        rows = read(copy)
        assert rows == [full[str(label['qa_id'])] for label in labels]
        yield con, rows


def comparison(labels, runs):
    by_id = {con: keyed(rows) for con, rows in runs.items()}
    all_ids = [str(row['qa_id']) for row in labels]
    retrieval = by_id['RetrieveK']
    covered = [row for row in labels if set(row['evidence_pages']) <=
               set(retrieval[str(row['qa_id'])]['selected_pages'])]
    covered_ids = {str(row['qa_id']) for row in covered}
    subset = {'all': labels, 'covered': covered,
              'uncovered': [row for row in labels if str(row['qa_id']) not in covered_ids],
              'common_success': [row for row in labels if all(
                  by_id[con][str(row['qa_id'])]['status'] == 'ok' for con in ARMS)]}
    grouped = {}
    for name, members in subset.items():
        keys = [str(row['qa_id']) for row in members]
        rows = {con: [by_id[con][key] for key in keys] for con in ARMS}
        grouped[name] = {
            'qa_count': len(keys), 'deck_count': len({row['deck_name'] for row in members}),
            'qa_ids': keys, 'conditions': {
                con: {'metrics': score(members, rows[con]) if keys else None,
                      'status_counts': dict(Counter(row['status'] for row in rows[con]))} for con in ARMS}}
    baseline = load(OUTPUT / 'baseline_diagnostics.json')['groups']
    assert all_ids == list(map(str, baseline['multi']['qa_ids']))
    for key in ('covered', 'uncovered'):
        assert grouped[key]['qa_ids'] == list(map(str, baseline[f'multi_{key}']['qa_ids']))
    cases = {}
    for label in subset['common_success']:
        key = str(label['qa_id'])
        full, retrieve, oracle = [by_id[con][key] for con in ARMS]
        full_correct, retrieve_correct, oracle_correct = [
            bool(score([label], [row])['QA']['EM']) for row in (full, retrieve, oracle)]
        for con, correct in zip(CONDITIONS, (full_correct, retrieve_correct)):
            if correct == oracle_correct:
                continue
            stratum = f"{con}_{'Oracle_only' if oracle_correct else 'baseline_only'}"
            if stratum not in cases:
                cases[stratum] = {'qa_id': key, 'deck': label['deck_name'], 'question': label['question'],
                                  'answer': label['answer'], 'input_pages': {con: by_id[con][key]['selected_pages'] for con in ARMS},
                                  'predictions': {con: by_id[con][key]['answer_parsed'] for con in ARMS}}
    return grouped, cases


def resource_table(labels, runs):
    deck_counts = Counter(row['deck_name'] for row in labels)
    ocr = {}
    for deck in deck_counts:
        record = load(WORK / 'ocr/apple_vision_rev3/test' / deck / 'cost.json')
        assert record['pages_processed'] == 20
        ocr[deck] = record['ocr_process_seconds']
    rank_file = RESULTS / 'retrieval_test_fixed_v2_cost.json'
    ranking = load(rank_file)
    assert set(ranking) == set(keyed(read(RESULTS / 'test_labels.json')))
    keys = [str(row['qa_id']) for row in labels]
    table = {}
    for con, rows in runs.items():
        measured, timing = observed_costs(rows, COST_FIELDS)
        table[con] = {'count': len(rows), 'selected_input_pages': distribution(
            [len(row['selected_pages']) for row in rows]),
            'measured': measured,
            'missing': {key: len(rows) - info['count'] for key, info in measured.items()}}
        if con == 'RetrieveK':
            cached_ocr = [row['end_to_end_seconds'] + ranking[str(row['qa_id'])] for row in timing]
            first = [seconds + ocr[row['deck_id']] / deck_counts[row['deck_id']]
                     for row, seconds in zip(timing, cached_ocr)]
            table[con]['retrieval'] = {
                'ocr_deck_seconds': distribution(list(ocr.values())),
                'rank_query_seconds': distribution([ranking[key] for key in keys]),
                'first_processing_amortized_seconds': distribution(first),
                'ocr_cache_reuse_seconds': distribution(cached_ocr),
                'ocr_and_ranking_cache_reuse_seconds': measured['end_to_end_seconds'],
                'preprocessing_plus_known_answer_seconds': (
                    sum(ocr.values()) + sum(ranking[key] for key in keys) + measured['end_to_end_seconds']['total']),
                'all_answer_latencies_measured': len(timing) == len(rows),
                'ranking_cost_sha256': digest(rank_file)}
    return table


def paired(group):
    result = {}
    for con in CONDITIONS:
        out = OUTPUT / f'oracle_minus_{con.lower()}_paired.json'
        subprocess.run([sys.executable, str(WORK / 'paired_statistics.py'), '--labels', str(RUN / 'labels.json'),
                        '--a', str(OUTPUT / f'oracle_reference_{con}'), '--b', str(RUN), '--output', str(out),
                        '--seed', str(SEED), '--replicates', str(REPLICATES)], check=True, capture_output=True, text=True)
        data = load(out)
        assert (data['qa_count'], data['deck_count'], data['seed'], data['replicates']) == (
            group['qa_count'], group['deck_count'], SEED, REPLICATES)
        metrics = group['conditions']
        for task in ('QA', 'Evidence', 'Main'):
            for metric in ('EM', 'F1'):
                point = metrics[ORACLE]['metrics'][task][metric] - metrics[con]['metrics'][task][metric]
                assert math.isclose(data['differences'][f'{task}_{metric}']['estimate'], point, abs_tol=1e-12)
        result[con] = data
    return result


def markdown(data):
    groups, costs = data['groups'], data['costs']
    all_group = groups['all']
    lines = ['# SlideVQA 后续实验报告', '',
             '工作包 A、B、C 已完成。D 等待用户提交人工核查记录，尚未启动。', '',
             '## A 基线补充分析', '',
             '已在原测试集 2,215 题按证据页数、检索覆盖和执行状态分组，并保留逐题四格表和案例。'
             '覆盖根据 RetrieveK 的实际候选页判断。', '',
             '[中文分析](baseline_diagnostics.md) · [逐题分组及四格表](baseline_diagnostics.json)', '',
             '## B OracleAnnotated 同题对照', '',
             f"纳入 {all_group['qa_count']} 题、{all_group['deck_count']} 个 slide deck，选题条件为官方证据页去重后超过一页。"
             '这是基线完成后的探索性诊断。Oracle 使用官方标注选页，证据分数仅作为附带观测。'
             '各条件使用相同题目，执行失败计零。', '',
             '| 条件 | QA EM | QA F1 | Evidence EM / F1 | Main EM / F1 | 失败数及类别 |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    for con, record in all_group['conditions'].items():
        m = record['metrics']
        status = ', '.join(f'{s} {n}' for s, n in sorted(record['status_counts'].items()) if s != 'ok')
        failures = all_group['qa_count'] - record['status_counts'].get('ok', 0)
        lines.append(f"| {con} | {m['QA']['EM']:.2%} | {m['QA']['F1']:.2%} | "
                     f"{m['Evidence']['EM']:.2%} / {m['Evidence']['F1']:.2%} | "
                     f"{m['Main']['EM']:.2%} / {m['Main']['F1']:.2%} | {failures}" + (f'（{status}）' if status else '') + ' |')
    lines += ['', f'同题差值按 slide deck 配对抽样 {REPLICATES:,} 次，种子为 {SEED}。差值及 95% 区间均为百分点。', '',
              '| 比较 | QA EM 差值 [95% 区间] | QA F1 差值 [95% 区间] |',
              '| --- | ---: | ---: |']
    for con, result in data['paired'].items():
        cells = []
        for key in ('QA_EM', 'QA_F1'):
            estimate = result['differences'][key]
            lo, hi = estimate['ci95']
            cells.append(f"{100 * estimate['estimate']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
        lines.append(f'| OracleAnnotated − {con} | ' + ' | '.join(cells) + ' |')
    lines += ['', '| 补充分组 | 题数 / deck 数 | Full20 QA EM / F1 | RetrieveK QA EM / F1 | OracleAnnotated QA EM / F1 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name, title in [('covered', 'RetrieveK 完整覆盖'), ('uncovered', 'RetrieveK 未完整覆盖'),
                        ('common_success', '三组均执行成功')]:
        group = groups[name]
        rows = [v['metrics'] for v in group['conditions'].values()]
        cells = [f"{m['QA']['EM']:.2%} / {m['QA']['F1']:.2%}" if m else '—' for m in rows]
        lines.append(f"| {title} | {group['qa_count']} / {group['deck_count']} | " + ' | '.join(cells) + ' |')
    lines += ['', '覆盖分组为观察结果。选页同时改变了标注证据的可见性、非标注页面和上下文规模。'
              '其他页面可能提供充分证据，官方选页也可能仍有读取、推理或标注充分性问题。'
              '共同成功组仅供补充，主表保留所有失败。', '']
    for con in CONDITIONS:
        changes = []
        for name, title in [('covered', '完整覆盖'), ('uncovered', '未完整覆盖')]:
            arms = groups[name]['conditions']
            if groups[name]['qa_count']:
                change = arms[ORACLE]['metrics']['QA']['F1'] - arms[con]['metrics']['QA']['F1']
                changes.append(f'{title} {100 * change:+.2f} 个百分点')
        if changes:
            lines.append(f'- Oracle 相对 {con} 的 QA F1 差值为' + '、'.join(changes) + '。')
    if data['answer_change_cases']:
        lines += ['', '下列为执行成功且答案 EM 改变的示例，用于展示不同输入页组合下的答题表现。', '']
        examples = {case['qa_id']: case for case in data['answer_change_cases'].values()}
        for case in examples.values():
            lines.append(f"- QA {case['qa_id']}。官方答案「{case['answer']}」，Full20「{case['predictions']['Full20']}」，"
                         f"RetrieveK「{case['predictions']['RetrieveK']}」，OracleAnnotated「{case['predictions'][ORACLE]}」。"
                         f"RetrieveK 输入页 {case['input_pages']['RetrieveK']}，Oracle 输入页 {case['input_pages'][ORACLE]}。")
    lines += ['', '### 输入与资源', '',
              '表中为观测均值与观测数。单题管线耗时含独立进程及模型加载。'
              '不同条件的运行时段未交错，时间仅用于观察。MLX 峰值是分配器的内存观测。', '',
              '| 观测量 | Full20 | RetrieveK | OracleAnnotated |', '| --- | ---: | ---: | ---: |']
    fields = {'selected_input_pages': '计划输入页数', 'end_to_end_seconds': '回答管线（秒）',
              'model_load_seconds': '加载（秒）', 'preprocess_seconds': '模型输入预处理（秒）',
              'answer_generation_seconds': '生成（秒）', 'input_tokens': '输入 token', 'visual_tokens': '视觉 token',
              'generation_tokens': '输出 token', 'mlx_peak_memory_bytes': 'MLX 峰值（GiB）', 'model_calls': '模型调用'}
    for key, title in fields.items():
        cells = []
        for con in ARMS:
            record = costs[con]
            obs = record[key] if key == 'selected_input_pages' else record['measured'][key]
            factor = 2**30 if key == 'mlx_peak_memory_bytes' else 1
            cells.append(f"{obs['mean']/factor:,.2f}（{obs['count']}/{record['count']}）" if obs['count'] else '—')
        lines.append(f'| {title} | ' + ' | '.join(cells) + ' |')
    retrieval = costs['RetrieveK']['retrieval']
    lines += ['', 'RetrieveK 的 OCR 开销按本次同题子集对每个 deck 摊一次，并为每题加一次 BM25。'
              '下列时间为各阶段的记账之和，尚有管线外的调度与文件读取。', '',
              '| RetrieveK 阶段口径 | 均值（秒） | 观测数 |', '| --- | ---: | ---: |']
    for key, title in [('first_processing_amortized_seconds', '首次处理，含摊销 OCR 和 BM25'),
                       ('ocr_cache_reuse_seconds', '复用 OCR，重新排序'),
                       ('ocr_and_ranking_cache_reuse_seconds', '同时复用 OCR 和排序')]:
        obs = retrieval[key]
        mean = f"{obs['mean']:.2f}" if obs['count'] else '—'
        lines.append(f"| {title} | {mean} | {obs['count']}/{all_group['qa_count']} |")
    lines += ['', '开发集三题的页码、图像数量、token 和评分衔接已验证。测试逐题保存 attempt、输入及原始输出。'
              '本次正式启动前归档了一份仅预检生成的旧编排器清单，归档时正式题尚无 attempt。', '',
              '[选题清单](oracle_selection.json) · [锁定配置](oracle_test/manifest.json) · '
              '[运行摘要](oracle_test/summary.json) · [结构化对照与成本](oracle_comparison.json) · '
              '[Oracle − Full20](oracle_minus_full20_paired.json) · [Oracle − RetrieveK](oracle_minus_retrievek_paired.json)']
    return '\n'.join(lines)


def build_report():
    summary = RUN / 'summary.json'
    if not summary.exists():
        raise SystemExit('Oracle is still awaiting a complete verified run. No final report written.')
    verify_run('dev')
    labels, predictions, validated = verify_run('test')
    runs = dict(references(labels))
    runs[ORACLE] = predictions
    groups, cases = comparison(labels, runs)
    assert (groups['all']['qa_count'], groups['all']['deck_count']) == (567, 250)
    assert groups['all']['conditions'][ORACLE]['metrics'] == validated['metrics']
    data = {'groups': groups, 'costs': resource_table(labels, runs), 'paired': paired(groups['all']),
            'answer_change_cases': cases, 'oracle_summary_sha256': digest(summary)}
    write(OUTPUT / 'oracle_comparison.json', data)
    (OUTPUT / 'followup_report.md').write_text(markdown(data))
    print(OUTPUT / 'followup_report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true', help='Wait for the active Oracle coordinator to release its lock')
    args = parser.parse_args()
    if args.wait:
        with (OUTPUT / '.oracle.lock').open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            build_report()
    else:
        build_report()


if __name__ == '__main__':
    main()
