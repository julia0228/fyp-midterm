"""Run the frozen evidence-deletion matrix using the original MLX worker."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import subprocess
import sys
import time

from oracle_followup import OUTPUT as FOLLOWUP, PROTOCOL, WORKER, digest, load, pages, write
from prepare import RESULTS, WORK
from score import keyed, read, score
from summarize_oracle_followup import verify_run, verify_worker_trace

OUT = RESULTS / 'evidence_deletion_v1'
ROLES = WORK / 'config/deletion_dev_roles.json'
ENTRY = WORK / 'run_evidence_deletion.py'
PREFLIGHT = 21
PAYLOAD_FIELDS = {'qa_id', 'deck_name', 'question', 'selected_pages', 'images'}


def development_labels():
    human_path = RESULTS / 'human_review.json'
    dev_path = RESULTS / 'diagnostic_candidates_labels.json'
    human = {int(r['qa_id']): r for r in keyed(read(human_path)).values()}
    candidates = keyed(read(dev_path))
    assert len(candidates) == 100
    reviewed = {q for q, r in human.items() if r['review_status'] == 'completed'}
    assert len(reviewed) == 22
    excluded = {117: '人审确认第 3 页单独充分', 30: '官方 500 与人工提出的 700 存在统计范围争议'}
    for q in excluded:
        assert human[q]['strict_diagnostic_eligible'] is False
    roles = {int(q): mapping for q, mapping in load(ROLES).items()}
    assert set(roles) == reviewed - excluded.keys() and len(roles) == 20
    dev = []
    for index, (q, mapping) in enumerate(roles.items()):
        row, review = candidates[str(q)], human[q]
        assert row['deck_name'] == review['deck_id'] and pages(row) == sorted(review['evidence_pages'])
        evidence = sorted(set(review['human_verified_evidence_pages']))
        assert len(evidence) == 2 and evidence == sorted(mapping.values())
        assert review['classification'] == '确实需要多页' and review['reviewer'] == 'user'
        assert review.get('answer_review_status') != 'ambiguous' and review['user_statement']
        assert '没有替代' in review['alternative_evidence'] or '无替代' in review['alternative_evidence'] or (
            q == 7 and '未发现相关替代' in review['alternative_evidence'])
        if q in {7, 18, 21}:
            assert 'strict_diagnostic_eligible' not in review
        else:
            assert review['strict_diagnostic_eligible'] is True
        if index >= 10:
            assert review['evidence_roles'] == {str(p): role for role, p in mapping.items()}
        dev.append({**row, 'evidence_pages': evidence, 'roles': mapping,
                    'roles_source': 'review_fields' if index >= 10 else 'document_from_review',
                    'assistant_exposure': q == 7, 'human_review': review})
    assert len({r['deck_name'] for r in dev}) == 17
    return dev, [ROLES, human_path, dev_path], excluded, human


def freeze_inputs(include_dev):
    test, oracle, _ = verify_run('test')
    assert len(test) == 567 and len({row['deck_name'] for row in test}) == 250
    assert Counter(len(row['evidence_pages']) for row in test) == {2: 562, 3: 5}
    source_paths = [PROTOCOL, ENTRY, WORKER, RESULTS / 'test_labels.json',
                    RESULTS / 'image_audit_test.json',
                    WORK / 'oracle_followup.py', WORK / 'summarize_oracle_followup.py',
                    *(FOLLOWUP / name for name in ('oracle_selection.json', 'oracle_test/manifest.json',
                      'oracle_test/predictions.json', 'oracle_test/summary.json', 'oracle_test/result_hashes.json'))]
    inputs = {'test': test}
    exclusions = {}
    if include_dev:
        dev, dev_paths, excluded, human = development_labels()
        inputs = {'dev': dev, **inputs}
        source_paths.extend([*dev_paths, RESULTS / 'image_audit_dev.json'])
        exclusions = {str(q): {'reason': reason, 'review': human[q]}
                      for q, reason in excluded.items()}
    common = {**load(PROTOCOL)['settings'], 'sources': {str(p): digest(p) for p in source_paths},
              'preflight_qa_id': PREFLIGHT, 'dev_exclusions': exclusions,
              'reused_complete_test_predictions': len(oracle)}
    scopes, hashes = {}, {}
    for split, labels in inputs.items():
        audit = load(RESULTS / f'image_audit_{split}.json')['pages']
        expected = {(r['deck_id'], r['page']): r['sha256'] for r in audit}
        tasks = []
        ordered = sorted(labels, key=lambda row: int(row['qa_id']) != PREFLIGHT) if split == 'dev' else labels
        for row in ordered:
            full, deck = row['evidence_pages'], row['deck_name']
            assert full == sorted(set(full)) and len(full) in (2, 3)
            images = {p: WORK / 'images' / split / deck / f'{p:02}.jpg' for p in full}
            for p, path in images.items():
                if str(path) not in hashes:
                    hashes[str(path)] = digest(path)
                    assert hashes[str(path)] == expected[deck, p], path
            removals = [None, *full] if split == 'dev' else full
            for removed in removals:
                kept = [p for p in full if p != removed]
                assert set(kept) == set(full) - {removed} and len(kept) == len(full) - int(removed is not None)
                condition = 'EvidenceComplete' if removed is None else 'EvidenceDeleteOne'
                payload = {**{k: row[k] for k in ('qa_id', 'deck_name', 'question')},
                           'selected_pages': kept, 'images': [str(images[p]) for p in kept]}
                tasks.append({'split': split, 'qa_id': row['qa_id'], 'condition': condition, 'removed_page': removed,
                              'original_evidence_pages': full, 'payload': payload})
        scopes[split] = (labels, tasks)
    assert len(scopes['test'][1]) == 1139
    if include_dev:
        assert len(scopes['dev'][1]) == 60
    assert Counter(len(job['original_evidence_pages']) for job in scopes['test'][1]) == {2: 1124, 3: 15}
    write(OUT / 'input_hashes.json', hashes, freeze=True)
    for split, (labels, tasks) in scopes.items():
        assert len({str(item_path(t)) for t in tasks}) == len(tasks)
        write(OUT / split / 'labels.json', labels, freeze=True)
        write(OUT / split / 'tasks.json', tasks, freeze=True)
    common['input_hashes_sha256'] = digest(OUT / 'input_hashes.json')
    common['scope_hashes'] = {f'{s}/{p}.json': digest(OUT / s / f'{p}.json')
                              for s in scopes for p in ('labels', 'tasks')}
    write(OUT / 'manifest.json', common, freeze=True)
    for condition in ('EvidenceComplete', 'EvidenceDeleteOne'):
        write(OUT / f'{condition}.json', {**load(PROTOCOL)['settings'], 'condition': condition,
             'deletion_manifest_sha256': digest(OUT / 'manifest.json')}, freeze=True)
    return scopes


def item_path(task):
    removed = task['removed_page']
    suffix = 'none' if removed is None else f'{removed:02}'
    return OUT / task['split'] / 'items' / str(task['qa_id']) / task['condition'] / suffix


def execute(task, attempt_lock):
    folder = item_path(task)
    attempt_path, payload_path = folder / 'attempt.json', folder / 'payload.json'
    result_path = folder / 'result.json'
    config_path = OUT / f"{task['condition']}.json"
    config = load(config_path)
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    payload = task['payload']
    assert set(payload) == PAYLOAD_FIELDS
    if attempt_path.exists():
        attempt = load(attempt_path)
        assert attempt['number'] == 1 and attempt['config_hash'] == cfg_hash
        assert load(payload_path) == payload and digest(payload_path) == attempt['payload_sha256']
    if result_path.exists():
        assert attempt_path.exists()
        result = load(result_path)
        validate(task, result, config, cfg_hash)
        return result, 'reused'
    base = {k: v for k, v in task.items() if k != 'payload'}
    base.update(deck_id=payload['deck_name'], selected_pages=payload['selected_pages'], config_hash=cfg_hash,
                answer_raw='', answer_parsed='', predicted_evidence_pages=[], evidence_pages=[],
                model_calls=None, end_to_end_seconds=None, input_tokens=None, visual_tokens=None,
                generation_tokens=None, mlx_peak_memory_bytes=None)
    if attempt_path.exists():
        result, action = {**base, 'status': 'interrupted'}, 'interrupted'
    else:
        write(payload_path, payload, freeze=True)
        write(attempt_path, {'number': 1, 'config_hash': cfg_hash, 'started_unix': time.time(),
                             'payload_sha256': digest(payload_path)}, freeze=True)
        raw = folder / 'worker_result.json'
        start = time.monotonic()
        with (folder / 'worker.log').open('w') as log:
            try:
                worker = subprocess.run([sys.executable, str(WORKER), '--worker', str(payload_path),
                                         str(config_path), str(raw)], stdout=log, stderr=log,
                                        timeout=config['timeout_seconds'], pass_fds=attempt_lock)
                status = 'backend_error' if worker.returncode else 'missing_result'
            except subprocess.TimeoutExpired:
                status = 'timeout'
        result = {**base, 'status': status, 'end_to_end_seconds': time.monotonic()-start}
        if raw.exists():
            result.update(load(raw))
        action = 'executed'
    validate(task, result, config, cfg_hash)
    write(result_path, result, freeze=True)
    return result, action


def validate(task, result, config, cfg_hash):
    for key in ('split', 'qa_id', 'condition', 'removed_page', 'original_evidence_pages'):
        assert result[key] == task[key], key
    payload = task['payload']
    assert result['config_hash'] == cfg_hash and result['deck_id'] == payload['deck_name']
    assert result['selected_pages'] == payload['selected_pages']
    if result['status'] in ('ok', 'parse_error'):
        assert result['model_calls'] == 1
        assert len(result['image_grid_thw']) == len(payload['images'])
        assert result['input_tokens'] == result['reported_prompt_tokens']
        verify_worker_trace(item_path(task), payload, result, config)


def run_scope(split, labels, tasks, locks):
    folder = OUT / split
    journal = folder / 'events.jsonl'
    progress_file = folder / 'progress.json'
    hash_file = folder / 'result_hashes.json'
    known = load(hash_file) if hash_file.exists() else {}
    hashes, committed = {}, []
    truth = keyed(labels)
    for index, task in enumerate(tasks, 1):
        path = item_path(task) / 'result.json'
        key = str(path.relative_to(folder))
        if key in known:
            assert digest(path) == known[key], key
        result, action = execute(task, locks)
        hashes[key] = digest(path)
        write(hash_file, {**known, **hashes})
        committed.append(result)
        counters = dict(Counter(row['status'] for row in committed))
        event = {'split': split, 'qa_id': task['qa_id'], 'condition': task['condition'], 'removed_page': task['removed_page'],
                 'time_unix': time.time(), 'completed': index, 'target': len(tasks), 'status_counts': counters,
                 'status': result['status'], 'action': action}
        if action != 'reused':
            with journal.open('a') as stream:
                stream.write(json.dumps(event) + '\n')
            print(json.dumps(event), flush=True)
        write(progress_file, {**event, 'complete': index == len(tasks)})
        if action == 'executed' and result['status'] in ('backend_error', 'missing_result', 'inference_error'):
            raise RuntimeError(f"Worker stopped on {path}. Inspect worker.log before resuming.")
        if split == 'dev' and index == 3:
            assert {row['qa_id'] for row in committed} == {PREFLIGHT}
            assert all(row['status'] in ('ok', 'parse_error') for row in committed)
            preflight = [{'condition': r['condition'], 'selected_pages': r['selected_pages'],
                          'status': r['status'], 'qa': score([truth[str(r['qa_id'])]], [r])['QA']}
                         for r in committed]
            write(folder / 'preflight.json', preflight, freeze=True)
    assert set(known) <= set(hashes)
    write(folder / 'predictions.json', committed, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--split', choices=('dev', 'test', 'both'), default='test')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (FOLLOWUP / '.oracle.lock').open('a') as prior_lock, (OUT / '.run.lock').open('a') as lock:
        for file in (prior_lock, lock):
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scopes = freeze_inputs(args.split != 'test')
        print(json.dumps({'dev_tasks': len(scopes['dev'][1]) if 'dev' in scopes else 0,
                          'test_tasks': 1139, 'reuse_oracle': 567,
                          'prepare_only': args.prepare_only}), flush=True)
        if args.prepare_only:
            return
        inherited = (prior_lock.fileno(), lock.fileno())
        if args.split in ('dev', 'both'):
            run_scope('dev', *scopes['dev'], inherited)
        if args.split in ('test', 'both'):
            if 'dev' in scopes:
                assert len(load(OUT / 'dev/predictions.json')) == 60
                assert len(load(OUT / 'dev/preflight.json')) == 3
            run_scope('test', *scopes['test'], inherited)


if __name__ == '__main__':
    main()
