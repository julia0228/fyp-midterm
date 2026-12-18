"""Analyze existing baseline predictions."""
from collections import Counter
import json

from oracle_followup import OUTPUT, PROTOCOL, digest, load, pages, write
from prepare import RESULTS, WORK
from score import keyed, read, score

CONDITIONS = ('Full20', 'RetrieveK')


def count_metrics(labels, predictions):
    if not labels:
        return {'n': 0, 'status_counts': {}, 'QA': None}
    metrics = score(labels, predictions)
    return {'n': len(labels), 'status_counts': dict(Counter(row['status'] for row in predictions)),
            'QA': metrics['QA']}


def baseline_diagnostics():
    protocol = load(PROTOCOL)
    labels_path = RESULTS / 'test_labels.json'
    labels = read(labels_path)
    truth = keyed(labels)
    assert len(truth) == 2215
    run_paths = {con: RESULTS / protocol['run_names'][con] for con in CONDITIONS}
    predictions = {con: keyed(read(run / 'predictions.json')) for con, run in run_paths.items()}
    assert all(set(rows) == set(truth) for rows in predictions.values())
    retrieval_path = RESULTS / 'retrieval_test_fixed_v2.json'
    retrieval = load(retrieval_path)['items']
    assert set(retrieval) == set(truth)
    tables_path = RESULTS / 'formal_v2_result_tables.json'
    cases_path = RESULTS / 'formal_v2_cases.json'
    tables = load(tables_path)
    cases = keyed(load(cases_path)['cases'])
    assert set(cases) == set(truth)
    for path, expected in tables['source_sha256'].items():
        assert digest(RESULTS / path) == expected, path
    groups = {'all': [], 'single': [], 'multi': [], 'covered': [], 'uncovered': [],
              'single_covered': [], 'single_uncovered': [], 'multi_covered': [], 'multi_uncovered': [],
              'common_success': []}
    cells = {name: {} for name in ('both_correct', 'only_Full20_correct', 'only_RetrieveK_correct', 'neither_correct')}
    discordant = {}
    for key, label in truth.items():
        f, r = (predictions[con][key] for con in CONDITIONS)
        assert f['deck_id'] == r['deck_id'] == label['deck_name']
        assert r['selected_pages'] == sorted(retrieval[key]['ranking'][:4])
        evidence = pages(label)
        covered = set(evidence) <= set(r['selected_pages'])
        evidence_group = 'multi' if len(evidence) > 1 else 'single'
        coverage_group = 'covered' if covered else 'uncovered'
        for group in ('all', evidence_group, coverage_group, f'{evidence_group}_{coverage_group}'):
            groups[group].append(key)
        statuses = '/'.join(row['status'] for row in (f, r))
        if statuses == 'ok/ok':
            groups['common_success'].append(key)
        correct = []
        for con, row in zip(CONDITIONS, (f, r)):
            observed = cases[key]['conditions'][protocol['run_names'][con]]
            for field in ('status', 'answer_raw', 'answer_parsed', 'selected_pages', 'predicted_evidence_pages'):
                assert observed[field] == row[field]
            em = score([label], [row])['QA']['EM']
            assert em == observed['official_metrics']['QA']['EM']
            correct.append(bool(em))
        cell = {(True, True): 'both_correct', (True, False): 'only_Full20_correct',
                (False, True): 'only_RetrieveK_correct', (False, False): 'neither_correct'}[tuple(correct)]
        cells[cell].setdefault(statuses, []).append(int(key))
        if statuses == 'ok/ok' and correct[0] != correct[1]:
            discordant.setdefault((cell, evidence_group, coverage_group), []).append(key)

    def metrics(keys):
        return {con: count_metrics([truth[k] for k in keys], [predictions[con][k] for k in keys])
                for con in CONDITIONS}

    group_metrics = {name: metrics(keys) for name, keys in groups.items()}
    for row in tables['primary_baseline_table']:
        qa = group_metrics['all'][row['condition']]['QA']
        assert abs(qa['EM'] - row['qa_em']) < 1e-12 and abs(qa['F1'] - row['qa_f1']) < 1e-12
    selected = []
    used_decks = set()
    discordant_groups = []
    for (cell, stratum, coverage), keys in sorted(discordant.items()):
        discordant_groups.append({'winner': cell, 'evidence': stratum, 'coverage': coverage,
                                  'n': len(keys), 'qa_ids': list(map(int, keys))})
        for key in sorted(keys, key=int):
            if cases[key]['deck_id'] in used_decks:
                continue
            used_decks.add(cases[key]['deck_id'])
            selected.append({'winner': cell, 'evidence': stratum, 'coverage': coverage, **cases[key]})
            break
    source_paths = [labels_path, retrieval_path, tables_path, cases_path,
                    *(run / 'predictions.json' for run in run_paths.values())]
    source_hashes = {str(path.relative_to(RESULTS)): digest(path) for path in source_paths}
    selection = load(OUTPUT / 'oracle_selection.json')
    oracle_ids = [row['qa_id'] for row in selection['items']]
    assert [int(k) for k in groups['multi']] == oracle_ids
    for con in CONDITIONS:
        path = OUTPUT / f'oracle_reference_{con}/predictions.json'
        write(path, [predictions[con][str(q)] for q in oracle_ids], freeze=True)
        path.chmod(0o444)
        write(path.parent / 'provenance.json',
              {'split': 'test', 'qa_count': len(oracle_ids), 'selection_sha256': digest(OUTPUT / 'oracle_selection.json'),
               'source': str(run_paths[con] / 'predictions.json'),
               'source_sha256': digest(run_paths[con] / 'predictions.json'), 'copy_sha256': digest(path)}, freeze=True)
    write(OUTPUT / 'baseline_diagnostics.json', {
        'split': 'test', 'alignment_key': ['split', 'qa_id'], 'condition_status_order': CONDITIONS,
        'coverage_rule': 'Official evidence page set is contained in RetrieveK selected_pages.',
        'source_sha256': source_hashes,
        'groups': {name: {'qa_ids': list(map(int, groups[name])), 'metrics': value}
                   for name, value in group_metrics.items()},
        'qa_em_cells_by_status_pair': cells, 'discordant_common_success': discordant_groups,
        'illustrative_selection_rule': 'Lowest qa_id in each ordered stratum from an unused deck.',
        'illustrative_cases': selected})
    descriptions = {'all': '全部测试题', 'single': '单页标注', 'multi': '多页标注', 'covered': '完整覆盖',
                    'uncovered': '未完整覆盖', 'single_covered': '单页 · 完整覆盖',
                    'single_uncovered': '单页 · 未完整覆盖', 'multi_covered': '多页 · 完整覆盖',
                    'multi_uncovered': '多页 · 未完整覆盖', 'common_success': '两组共同执行成功'}
    lines = ['# 基线补充分析', '', '覆盖依据是 RetrieveK 候选页包含全部官方标注页。各组使用表内题数作分母并将失败计零。'
             '共同成功组有选择效应，仅作为补充。分数以百分数表示。', '',
             '| 分组 | 题数 | Full20 QA EM / F1 | RetrieveK QA EM / F1 | Full20 状态 | RetrieveK 状态 |',
             '| --- | ---: | ---: | ---: | --- | --- |']
    for name, by_condition in group_metrics.items():
        f, r = (by_condition[c] for c in CONDITIONS)
        qa = [f"{m['QA']['EM']:.2%} / {m['QA']['F1']:.2%}" if m['QA'] else '—' for m in (f, r)]
        status = [', '.join(f'{k} {v}' for k, v in sorted(m['status_counts'].items())) for m in (f, r)]
        lines.append(f"| {descriptions[name]} | {f['n']} | {' | '.join(qa + status)} |")
    lines += ['', '## 答案 EM 四格表', '', '| 结果 | 总数 | 两组均成功 | 至少一组执行失败 |',
              '| --- | ---: | ---: | ---: |']
    names = {'both_correct': '两组均对', 'only_Full20_correct': '仅 Full20 对',
             'only_RetrieveK_correct': '仅 RetrieveK 对', 'neither_correct': '两组均未完全正确'}
    for name, split in cells.items():
        total = sum(map(len, split.values()))
        both_ok = len(split.get('ok/ok', []))
        lines.append(f'| {names[name]} | {total} | {both_ok} | {total - both_ok} |')
    lines += ['', '## 共同成功但答案 EM 不同', '',
              '| 答对条件 | 标注页 | 完整覆盖 | 未完整覆盖 | 合计 |', '| --- | --- | ---: | ---: | ---: |']
    for cell in ('only_Full20_correct', 'only_RetrieveK_correct'):
        for stratum in ('single', 'multi'):
            counts = {g['coverage']: g['n'] for g in discordant_groups if g['winner'] == cell and g['evidence'] == stratum}
            c, u = counts.get('covered', 0), counts.get('uncovered', 0)
            lines.append(f'| {names[cell]} | {descriptions[stratum]} | {c} | {u} | {c + u} |')
    lines += ['', '下列例子展示可见页与输出的关系。遗漏标注页只证明候选覆盖不足，其他页面仍可能提供答案。']
    for x in selected:
        f, r = (x['conditions'][protocol['run_names'][c]] for c in CONDITIONS)
        lines += ['', f"- QA {x['qa_id']} · {names[x['winner']]} · {x['question']} "
                  f"官方答案「{x['standard_answer']}」，标注页 {x['annotated_evidence_pages']}。"
                  f"检索候选 {r['selected_pages']}，Full20 答「{f['answer_parsed']}」，RetrieveK 答「{r['answer_parsed']}」。"]
    lines += ['', '逐题编号、状态组合及源文件哈希见 [结构化分析](baseline_diagnostics.json)。', '']
    (OUTPUT / 'baseline_diagnostics.md').write_text('\n'.join(lines))



if __name__ == '__main__':
    baseline_diagnostics()
    print(OUTPUT / 'baseline_diagnostics.md')
