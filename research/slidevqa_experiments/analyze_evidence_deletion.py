"""Audit and summarize complete SlideVQA evidence deletion scopes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from oracle_followup import digest, load, write
from run_evidence_deletion import OUT, FOLLOWUP, item_path, validate
from score import keyed, score

METRICS = ('EM', 'F1')
CATEGORIES = (
    ('complete_right_all_deleted_wrong', '完整对，删除均错'),
    ('complete_right_some_deleted_right', '完整对，部分删除对'),
    ('complete_right_all_deleted_right', '完整对，删除均对'),
    ('complete_wrong_some_deleted_right', '完整错，至少一种删除对'),
    ('complete_wrong_all_deleted_wrong', '完整错，删除均错'),
)
A_ROLES = (
    ('complete', '完整双页'),
    ('drop_Selector', '删除定位页，只留答案页'),
    ('drop_Answer', '删除答案页，只留定位页'),
)
A_PATTERNS = {
    'answer_only': '仅答案页仍对', 'selector_only': '仅定位页仍对',
    'both_single_right': '两种单页都对', 'both_single_wrong': '两种单页都错',
}


def qa_metrics(label, prediction):
    metrics = score([label], [prediction])['QA']
    if prediction['status'] != 'ok':
        assert all(value == 0 for value in metrics.values())
    return metrics


def committed(split):
    folder = OUT / split
    tasks = load(folder / 'tasks.json')
    labels = keyed(load(folder / 'labels.json'))
    predictions = load(folder / 'predictions.json')
    hashes = load(folder / 'result_hashes.json')
    assert len(tasks) == len(predictions) == len(hashes) == (60 if split == 'dev' else 1139)
    progress = load(folder / 'progress.json')
    statuses = dict(Counter(p['status'] for p in predictions))
    assert progress['complete'] and progress['completed'] == progress['target'] == len(tasks)
    assert progress['status_counts'] == statuses
    expected_paths = set()
    for task, result in zip(tasks, predictions, strict=True):
        item = item_path(task)
        path = item / 'result.json'
        expected_paths.add(path)
        assert digest(path) == hashes[str(path.relative_to(folder))] and load(path) == result
        attempt = load(item / 'attempt.json')
        config = load(OUT / f"{task['condition']}.json")
        cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        assert attempt['number'] == 1 and attempt['config_hash'] == cfg_hash
        assert attempt['payload_sha256'] == digest(item / 'payload.json') and load(item / 'payload.json') == task['payload']
        validate(task, result, config, cfg_hash)
    assert expected_paths == set((folder / 'items').rglob('result.json'))
    assert {p.parent for p in expected_paths} == {p.parent for p in (folder / 'items').rglob('attempt.json')}
    return labels, tasks, predictions, statuses


def build_rows(split):
    labels, tasks, predictions, statuses = committed(split)
    full = keyed(load(FOLLOWUP / 'oracle_test/predictions.json')) if split == 'test' else {}
    variants = defaultdict(dict)
    for task, prediction in zip(tasks, predictions, strict=True):
        q, removed = str(task['qa_id']), task['removed_page']
        assert removed not in variants[q]
        variants[q][removed] = prediction
    rows, failures = [], []
    for q, label in labels.items():
        full_pages = label['evidence_pages']
        options = variants[q]
        assert set(options) == (set(full_pages) | ({None} if split == 'dev' else set()))
        intact = full[q] if split == 'test' else options[None]
        assert intact['deck_id'] == label['deck_name'] and intact['selected_pages'] == full_pages
        values = []
        for removed, prediction in [(None, intact), *((p, options[p]) for p in full_pages)]:
            assert prediction['selected_pages'] == [p for p in full_pages if p != removed]
            record = {'removed_page': removed, 'input_pages': prediction['selected_pages'],
                      'status': prediction['status'], 'answer': prediction['answer_parsed'],
                      'qa': qa_metrics(label, prediction)}
            values.append(record)
            if prediction['status'] != 'ok':
                path = (FOLLOWUP / 'oracle_test/items' / q / 'result.json') if split == 'test' and removed is None else (
                    item_path({'qa_id': label['qa_id'], 'split': split,
                               'condition': prediction['condition'], 'removed_page': removed}) / 'result.json')
                failures.append({'split': split, 'qa_id': q, **record, 'result_path': str(path)})
        complete, deleted = values[0], values[1:]
        row = {'split': split, 'qa_id': q, 'deck': label['deck_name'], 'question': label['question'],
               'official_answer': label['answer'], 'official_or_human_pages': full_pages,
               'complete': complete, 'deleted': deleted,
               'deleted_mean': {k: mean(d['qa'][k] for d in deleted) for k in METRICS},
               'all_ok': all(r['status'] == 'ok' for r in values)}
        row['drop'] = {k: complete['qa'][k] - row['deleted_mean'][k] for k in METRICS}
        if row['all_ok']:
            hits = sum(d['qa']['EM'] for d in deleted)
            if complete['qa']['EM']:
                category = 0 if hits == 0 else 2 if hits == len(deleted) else 1
            else:
                category = 3 if hits else 4
            row['category'] = CATEGORIES[category][0]
        if split == 'dev':
            row['roles'] = label['roles']
            row['roles_source'] = label['roles_source']
            row['assistant_exposure'] = label['assistant_exposure']
            row['page_facts'] = label['human_review']['page_facts']
            row['derivation'] = label['human_review']['derivation']
            row['removal_missing_information'] = label['human_review']['removal_missing_information']
            row['images'] = {str(p): str(item) for p in full_pages
                             for item in [next(t['payload']['images'][t['payload']['selected_pages'].index(p)]
                                               for t in tasks if str(t['qa_id']) == q and t['removed_page'] is None)]}
        rows.append(row)
    assert set(variants) == set(labels)
    return rows, failures, statuses


def aggregate(rows):
    success = [r for r in rows if r['all_ok']]
    success_two = [r for r in success if len(r['deleted']) == 2]
    two_right = [r for r in success_two if r['complete']['qa']['EM']]
    sensitive = [r['qa_id'] for r in two_right if not any(x['qa']['EM'] for x in r['deleted'])]
    return {
        'n': len(rows), 'decks': len({r['deck'] for r in rows}),
        'complete': {k: mean(r['complete']['qa'][k] for r in rows) for k in METRICS} if rows else None,
        'deleted': {k: mean(r['deleted_mean'][k] for r in rows) for k in METRICS} if rows else None,
        'drop': {k: mean(r['drop'][k] for r in rows) for k in METRICS} if rows else None,
        'common_success': len(success), 'failed_pair': len(rows) - len(success),
        'complete_status': dict(Counter(r['complete']['status'] for r in rows)),
        'deleted_status': dict(Counter(d['status'] for r in rows for d in r['deleted'])),
        'em_categories': {key: [r['qa_id'] for r in success if r['category'] == key] for key, _ in CATEGORIES},
        'two_page_sensitivity': {'qa_ids': sensitive, 'success_n': len(success_two), 'complete_right_n': len(two_right),
                                 'of_success': len(sensitive)/len(success_two) if success_two else None,
                                 'of_complete_right': len(sensitive)/len(two_right) if two_right else None},
    }


def role_analysis(rows):
    arms = defaultdict(list)
    patterns = {key: [] for key in A_PATTERNS}
    for row in rows:
        arms['complete'].append(row['complete'])
        d = {r['removed_page']: r for r in row['deleted']}
        for role, page in row['roles'].items():
            arms['drop_' + role].append(d[page])
        if row['all_ok'] and row['complete']['qa']['EM']:
            answer = bool(d[row['roles']['Selector']]['qa']['EM'])
            selector = bool(d[row['roles']['Answer']]['qa']['EM'])
            key = {(True, False): 'answer_only', (False, True): 'selector_only',
                   (True, True): 'both_single_right', (False, False): 'both_single_wrong'}[answer, selector]
            patterns[key].append(row['qa_id'])
    rates = {}
    for arm, items in arms.items():
        paired = [a['qa'] for a in arms['complete']]
        rates[arm] = {
            'n': len(items), 'status_counts': dict(Counter(x['status'] for x in items)),
            'qa': {k: mean(x['qa'][k] for x in items) for k in METRICS},
            'right': int(sum(x['qa']['EM'] for x in items)),
            'paired_drop': {k: mean(a[k] - b['qa'][k] for a, b in zip(paired, items, strict=True)) for k in METRICS},
        }
    return {'arms': rates, 'patterns': patterns}


def deck_bootstrap(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row['deck']].append([row['drop'][k] for k in METRICS])
    decks = sorted(buckets)
    counts = np.array([len(buckets[d]) for d in decks])
    sums = np.array([np.sum(buckets[d], axis=0) for d in decks])
    sampled = np.random.default_rng(20261202).integers(len(decks), size=(2000, len(decks)))
    values = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    bounds = np.quantile(values, [.025, .975], axis=0)
    point = sums.sum(axis=0) / counts.sum()
    return {'n': len(rows), 'decks': len(decks), 'seed': 20261202, 'replicates': 2000,
            'results': {k: {'point': float(point[i]), 'ci95': bounds[:, i].tolist()}
                        for i, k in enumerate(METRICS)}}


def percent(value):
    return '不可计算' if value is None else f'{value:.2%}'


def pp(value):
    return f'{100 * value:+.2f}'


def role_table(data):
    lines = ['| 开发集条件 | QA EM | QA F1 | 答对 | 失败 | EM 下降（百分点） | F1 下降（百分点） |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, title in A_ROLES:
        a = data['arms'][key]
        lines.append(f"| {title} | {percent(a['qa']['EM'])} | {percent(a['qa']['F1'])} | "
                     f"{a['right']}/{a['n']} | {a['n']-a['status_counts'].get('ok', 0)} | "
                     f"{pp(a['paired_drop']['EM'])} | {pp(a['paired_drop']['F1'])} |")
    return lines


def category_table(result):
    lines = ['| 共同成功题中的模式 | 题数 |', '| --- | ---: |']
    for key, title in CATEGORIES:
        lines.append(f"| {title} | {len(result['em_categories'][key])}/{result['common_success']} |")
    return lines


def plot(a, b):
    path = '/System/Library/Fonts/Supplemental/Arial.ttf'
    normal = ImageFont.truetype(path, 25)
    small = ImageFont.truetype(path, 20)
    title = ImageFont.truetype(path, 34)
    canvas = Image.new('RGB', (1250, 700), '#FFFFFF')
    draw = ImageDraw.Draw(canvas)
    draw.text((45, 35), 'SlideVQA evidence deletion | QA F1', fill='#142438', font=title)
    draw.text((45, 88), 'Full denominators, execution failures scored zero', fill='#465971', font=normal)
    x0, x1 = 435, 1125
    for t in range(0, 101, 20):
        x = x0 + (x1-x0)*t/100
        draw.line((x, 150, x, 602), fill='#DEE5EF', width=2)
        draw.text((x-15, 614), f'{t}%', fill='#465971', font=small)
    scores = [(name, a['roles']['arms'][key]['qa']['F1'], color) for (key, name, color) in [
        ('complete', 'A  Full evidence (n=20)', '#2563A5'),
        ('drop_Selector', 'A  Remove selector', '#397C6C'), ('drop_Answer', 'A  Remove answer page', '#397C6C')]]
    scores += [('B  Full evidence (n=567)', b['all']['complete']['F1'], '#2563A5'),
               ('B  Mean after one deletion', b['all']['deleted']['F1'], '#397C6C')]
    for (label, value, color), y in zip(scores, (176, 249, 322, 457, 530), strict=True):
        draw.text((45, y+8), label, fill='#142438', font=normal)
        dx = x0 + value*(x1-x0)
        draw.rounded_rectangle((x0, y, dx, y+37), radius=5, fill=color)
        draw.text((dx+10, y+8), f'{value:.2%}', fill='#142438', font=small)
    canvas.save(OUT / 'qa_f1_comparison.png')


def a_report(a, rows):
    lines = ['# A 人工核查开发题的证据角色消融', '',
             '20 题来自 17 套幻灯片，属于单人审阅的便利样本。前 10 题的角色由助手依据人工原文归纳，后 10 题使用人工记录中的角色字段。'
             '已知见过助手指引的 dev_7 单列敏感性分析。dev_117 的第 3 页单独充分。dev_30 有统计范围争议，两题均排除。', '',
             *role_table(a['roles']), '',
             f"三次均成功 {a['all']['common_success']}/20 题，至少一次失败 {a['all']['failed_pair']}/20 题。", '',
             *category_table(a['all']), '']
    lines += ['### 完整双页答对且三次执行均成功的单页模式', '',
              '| 模式 | 题数 | 题号 |', '| --- | ---: | --- |']
    patterns = a['roles']['patterns']
    for key, title in A_PATTERNS.items():
        lines.append(f"| {title} | {len(patterns[key])} | {', '.join(patterns[key]) or '—'} |")
    s = a['all']['two_page_sensitivity']
    n = len(s['qa_ids'])
    lines += ['', f"双页答对、任取单页都错的题占共同成功题 {n}/{s['success_n']}（{percent(s['of_success'])}），"
              f"占其中双页答对题 {n}/{s['complete_right_n']}（{percent(s['of_complete_right'])}）。", '',
              '### 三次均成功的同题结果', '', *role_table(a['common_success_roles']),
              '', '### 排除 dev_7 的敏感性分析', '', *role_table(a['without_dev_7_roles']),
              '', '### 逐题案例表', '', '| 题号 | 定位页 / 答案页 | 完整 EM / F1 | 仅答案页 EM / F1 | 仅定位页 EM / F1 |',
              '| --- | --- | --- | --- | --- |']
    def cell(values):
        return f"{values['qa']['EM']:.0%} / {values['qa']['F1']:.0%} ({values['status']})"
    for r in rows:
        roles = r['roles']
        d = {value['removed_page']: value for value in r['deleted']}
        lines.append(f"| dev_{r['qa_id']} | {roles['Selector']} / {roles['Answer']} | {cell(r['complete'])} | "
                     f"{cell(d[roles['Selector']])} | {cell(d[roles['Answer']])} |")
    return '\n'.join(lines + ['', '[原图案例](image_cases.md)']) + '\n'


def report(a, b):
    stats, paired, good = b['all'], b['bootstrap']['all'], b['common_success']
    lines = ['# SlideVQA 证据删除实验报告', '',
             f"A 完成 20 道人工核查题的 60 个输入，三次均成功 {a['all']['common_success']}/20 题。"
             f"B 完成 567 题的 1,139 个删除输入并复用 567 条 Oracle 预测，完整及删除变体均成功 {good['n']}/567 题。"
             f"A 的 QA F1 平均下降 {pp(a['all']['drop']['F1'])} 个百分点，B 下降 {pp(stats['drop']['F1'])} 个百分点。"
             'A 采用单人审阅的便利样本。B 以官方标注页定义删除操作，反映模型对输入的敏感性，是已有测试结果之后的探索性诊断。', '',
             '## 汇报用结果表', '',
             '| 范围 | 题数 | 完整 QA EM / F1 | 删一页均值 QA EM / F1 | EM / F1 下降（百分点） | 共同成功 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name, values in [('A 人工核查题', a['all']), ('B 官方标注题', stats),
                         ('B 两页子组', b['two_pages']), ('B 三页子组', b['three_pages']),
                         ('B 共同成功子集', good)]:
        full = ' / '.join(percent(values['complete'][k]) for k in METRICS) if values['n'] else '—'
        deletion = ' / '.join(percent(values['deleted'][k]) for k in METRICS) if values['n'] else '—'
        changes = ' / '.join(pp(values['drop'][k]) for k in METRICS) if values['n'] else '—'
        lines.append(f"| {name} | {values['n']} | {full} | {deletion} | {changes} | "
                     f"{values['common_success']}/{values['n']} |")
    lines += ['', '![QA F1 对照图](qa_f1_comparison.png)', '',
              '全量范围保留执行失败且以零分进入计算。先针对每道题平均各删除变体，再按题平均，所有题的权重相同。正值为删除后的下降。', '',
              '## A 证据角色消融', '', *role_table(a['roles']), '',
              '角色的逐题结果、相对双页降幅、三次均成功子集和排除已看过助手指引的 dev_7 的敏感性分析见 [A 报告](experiment_A.md)。'
              'dev_117 经人工核实第 3 页已经充分，dev_30 涉及官方答案 500 与人工提出 700 的统计范围争议。', '',
              '## B 官方证据逐页删除', '',
              f"主比较覆盖 {paired['n']} 题、{paired['decks']} 套幻灯片。按 deck 配对重抽样 2,000 次，固定种子 20261202，并用抽中 deck 的题数加权。"
              '测试集页面只依据官方标注处理。', '',
              '| 范围 | 题数 / deck | QA EM 下降及 95% 区间（百分点） | QA F1 下降及 95% 区间（百分点） |',
              '| --- | ---: | ---: | ---: |']
    for key, title in [('all', '全部'), ('two_pages', '两页'), ('three_pages', '三页'), ('common_success', '共同成功')]:
        bs = b['bootstrap'][key]
        if bs is not None:
            cells = []
            for k in METRICS:
                x = bs['results'][k]
                cells.append(f"{pp(x['point'])} [{pp(x['ci95'][0])}, {pp(x['ci95'][1])}]")
            lines.append(f"| {title} | {bs['n']} / {bs['decks']} | " + ' | '.join(cells) + ' |')
    counters = lambda c: '、'.join(f'{k} {v}' for k, v in sorted(c.items()))
    lines += ['', f"完整输入状态为 {counters(stats['complete_status'])}，1,139 个删除变体的执行状态为 "
              f"{counters(stats['deleted_status'])}。有至少一次执行失败的题为 {stats['failed_pair']}/{stats['n']}。", '',
              *category_table(stats), '']
    sensitivity = stats['two_page_sensitivity']
    n = len(sensitivity['qa_ids'])
    lines += [f"完整双页答对、任取单页都答错的两页题共 **{n} 道**。占两页共同成功题 "
              f"{n}/{sensitivity['success_n']}（{percent(sensitivity['of_success'])}），占其中完整双页答对题 "
              f"{n}/{sensitivity['complete_right_n']}（{percent(sensitivity['of_complete_right'])}）。"
              '类别及比例均从变体全部执行成功的题计算。三页题每次保留两页，只有 5 道，单列供描述。', '',
              '删页后的输入有时已缺少原题所需信息。保留原标准答案衡量匹配下降，逐题输出也可能受格式、图文读取、上下文或答案先验影响。', '',
              '## 原图案例', '', '[原图与逐变体对照](image_cases.md)', '',
              '## 复现与核验', '',
              '关闭重复推理进程后可用 manifest 中的命令恢复。逐变体保存尝试、实际载荷、处理后的图像和输出。'
              '无提交的已启动项计为中断，已提交项通过哈希核验后原样读取。', '',
              '[冻结清单](manifest.json) · [A 任务](dev/tasks.json) · [B 任务](test/tasks.json) · '
              '[A 预测](dev/predictions.json) · [B 删除预测](test/predictions.json) · '
              '[A 逐题表](dev/per_question.json) · [B 逐题表](test/per_question.json) · '
              '[B 汇总与区间](test/statistics.json) · [A 失败明细](dev/failures.json) · [B 失败明细](test/failures.json)', '']
    return '\n'.join(lines)


def write_a(rows, failures, statuses):
    result = {'all': aggregate(rows), 'roles': role_analysis(rows), 'new_status': statuses,
              'common_success_roles': role_analysis([r for r in rows if r['all_ok']]),
              'without_dev_7_roles': role_analysis([r for r in rows if r['qa_id'] != '7']),
              'without_dev_7': aggregate([r for r in rows if r['qa_id'] != '7'])}
    assert result['all']['n'] == 20 and result['all']['decks'] == 17
    write(OUT / 'dev/statistics.json', result)
    write(OUT / 'dev/per_question.json', rows)
    write(OUT / 'dev/failures.json', failures)
    (OUT / 'experiment_A.md').write_text(a_report(result, rows))
    return result


def write_b(rows, failures, statuses):
    subgroups = {'all': rows, 'common_success': [r for r in rows if r['all_ok']],
                 'two_pages': [r for r in rows if len(r['deleted']) == 2],
                 'three_pages': [r for r in rows if len(r['deleted']) == 3]}
    result = {name: aggregate(group) for name, group in subgroups.items()}
    assert [result[key]['n'] for key in ('all', 'two_pages', 'three_pages')] == [567, 562, 5]
    assert result['all']['decks'] == 250 and sum(statuses.values()) == 1139
    result['bootstrap'] = {name: deck_bootstrap(group) if group else None for name, group in subgroups.items()}
    for name, group in subgroups.items():
        for k in METRICS:
            if group:
                assert np.isclose(result['bootstrap'][name]['results'][k]['point'], result[name]['drop'][k])
    write(OUT / 'test/statistics.json', result)
    write(OUT / 'test/per_question.json', rows)
    write(OUT / 'test/failures.json', failures)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('test', 'dev', 'both'), default='test')
    args = parser.parse_args()
    manifest = load(OUT / 'manifest.json')
    for name, digest_value in manifest['sources'].items():
        assert digest(Path(name)) == digest_value, name
    for path, expected in manifest['scope_hashes'].items():
        assert digest(OUT / path) == expected
    assert digest(OUT / 'input_hashes.json') == manifest['input_hashes_sha256']
    if args.split == 'test':
        write_b(*build_rows('test'))
        print(OUT / 'test/statistics.json')
        return

    a = write_a(*build_rows('dev'))
    if args.split == 'dev':
        print(OUT / 'experiment_A.md')
        return
    b = write_b(*build_rows('test'))
    plot(a, b)
    if (OUT / 'image_cases.md').is_file():
        (OUT / 'report.md').write_text(report(a, b))
    print(OUT / 'test/statistics.json')



if __name__ == '__main__':
    main()
