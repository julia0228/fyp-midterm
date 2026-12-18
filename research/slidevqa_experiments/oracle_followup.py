"""Run the follow-up Oracle condition with the frozen formal inference worker."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare import OFFICIAL, RESULTS, WORK
from run_labeled import PROMPT
from score import keyed, read, score

OUTPUT = RESULTS / 'followup_v1'
PROTOCOL = RESULTS / 'locked_protocol_v2_1.json'
WORKER = WORK / 'run_labeled.py'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if freeze and path.exists():
        if load(path) != value:
            raise ValueError(f'Frozen content differs: {path}')
        return
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def pages(row):
    result = sorted(set(row['evidence_pages']))
    if not result or any(type(page) is not int or not 1 <= page <= 20 for page in row['evidence_pages']):
        raise ValueError(f"Invalid pages for {row['qa_id']}")
    return result


def prepare(split):
    protocol = load(PROTOCOL)
    for name, expected in protocol['code_sha256'].items():
        assert digest(WORK / name) == expected, name
    settings = protocol['settings']
    assert settings['prompt'] == PROMPT
    for name, version in settings['versions'].items():
        assert importlib.metadata.version(name) == version, name
    assert Path(settings['model']['snapshot_path']).is_dir()
    source = RESULTS / ('pilot_labels.json' if split == 'dev' else 'test_labels.json')
    image_audit = RESULTS / f'image_audit_{split}.json'
    rows = read(source)
    keyed(rows)
    if split == 'test':
        original = OFFICIAL / 'annotations/qa/test.jsonl'
        assert digest(original) == protocol['test_annotations_sha256']
        assert digest(image_audit) == protocol['test_image_audit_sha256']
        assert keyed(rows) == keyed(read(original)) and len(rows) == protocol['test_qa_count']
    chosen = [row for row in rows if len(pages(row)) > 1]
    if split == 'test':
        expected = load(RESULTS / 'retrieval_descriptive_audit.json')
        assert len(chosen) == expected['test_locked_k4']['4']['multi_evidence_count'] == 567, f'Selection had {len(chosen)} questions. Reconcile with audit before running.'
    else:
        assert len(chosen) == 3, 'Expected three multi-evidence questions in the fixed development pilot.'
    labels = [{**row, 'evidence_pages': pages(row)} for row in chosen]
    image_hashes = {(row['deck_id'], row['page']): row['sha256'] for row in load(image_audit)['pages']}
    items = []
    checked = {}
    for row in labels:
        deck = row['deck_name']
        images = []
        for page in row['evidence_pages']:
            path = WORK / 'images' / split / deck / f'{page:02d}.jpg'
            if path not in checked:
                checked[path] = digest(path)
                assert checked[path] == image_hashes[deck, page], path
            images.append(str(path))
        items.append({**{key: row[key] for key in ('qa_id', 'deck_name', 'question')},
                      'selected_pages': row['evidence_pages'], 'images': images})
    rule = 'Keep questions with more than one distinct official evidence page, in source order.'
    selection = {'split': split, 'rule': rule, 'rule_sha256': hashlib.sha256(rule.encode()).hexdigest(),
                 'labels_source': str(source), 'labels_source_sha256': digest(source),
                 'image_audit_sha256': digest(image_audit), 'qa_count': len(labels),
                 'deck_count': len({row['deck_name'] for row in labels}),
                 'items': [{'qa_id': row['qa_id'], 'deck_name': row['deck_name'],
                            'selected_pages': row['evidence_pages']} for row in labels]}
    if split == 'test':
        selection['prior_audit_sha256'] = digest(RESULTS / 'retrieval_descriptive_audit.json')
    manifest = {**settings, 'condition': 'OracleAnnotated', 'scope': split,
                'protocol_sha256': digest(PROTOCOL), 'worker_sha256': digest(WORKER),
                'coordinator_sha256': digest(Path(__file__)), 'qa_ids': [row['qa_id'] for row in labels],
                'uses_official_labels_for_image_selection': True}
    return labels, items, selection, manifest


def validate_result(result, job, cfg_hash, manifest):
    assert result['config_hash'] == cfg_hash
    assert result['qa_id'] == job['qa_id'] and result['deck_id'] == job['deck_name']
    assert result['selected_pages'] == job['selected_pages']
    assert result['condition'] == 'OracleAnnotated'
    if result['status'] in ('ok', 'parse_error'):
        assert result['model_calls'] == 1
        assert len(result['image_grid_thw']) == len(job['images'])
        assert result['input_tokens'] == result['reported_prompt_tokens']
        assert result['input_tokens'] + manifest['max_tokens'] <= manifest['total_token_limit']


def run_item(run, job, cfg_hash, manifest, lock_fd):
    folder = run / 'items' / str(job['qa_id'])
    result_path = folder / 'result.json'
    attempt = folder / 'attempt.json'
    payload = folder / 'payload.json'
    if result_path.exists() or attempt.exists():
        assert load(attempt)['config_hash'] == cfg_hash and load(attempt)['attempt_number'] == 1
        assert load(payload) == job
    if result_path.exists():
        result = load(result_path)
        validate_result(result, job, cfg_hash, manifest)
        return result
    base = {'run_id': run.name, 'qa_id': job['qa_id'], 'deck_id': job['deck_name'],
            'condition': 'OracleAnnotated', 'selected_pages': job['selected_pages'],
            'answer_parsed': '', 'answer_raw': '', 'evidence_pages': [], 'predicted_evidence_pages': [],
            'config_hash': cfg_hash}
    if attempt.exists():
        result = {**base, 'status': 'interrupted', 'end_to_end_seconds': None}
    else:
        write(payload, job, freeze=True)
        assert set(job) == {'qa_id', 'deck_name', 'question', 'selected_pages', 'images'}
        write(attempt, {'attempt_number': 1, 'config_hash': cfg_hash, 'started_unix': time.time()}, freeze=True)
        raw = folder / 'worker_result.json'
        start = time.perf_counter()
        with (folder / 'worker.log').open('w') as log:
            try:
                worker = subprocess.run([sys.executable, str(WORKER), '--worker', str(payload),
                                         str(run / 'manifest.json'), str(raw)], stdout=log, stderr=log,
                                        timeout=manifest['timeout_seconds'], pass_fds=(lock_fd,))
                status = 'backend_error' if worker.returncode else 'missing_result'
            except subprocess.TimeoutExpired:
                status = 'timeout'
        elapsed = time.perf_counter() - start
        if status == 'backend_error':
            log_text = (folder / 'worker.log').read_text()
            if any(term in log_text.lower() for term in ('out of memory', 'failed to allocate', 'resource exhausted')):
                status = 'resource_limit'
            if 'Metal' in log_text and not raw.exists():
                print(f"Metal backend error on {job['qa_id']}; check worker log before continuing", flush=True)
        result = {**base, 'status': status}
        if raw.exists():
            try:
                result.update(load(raw))
            except (ValueError, TypeError):
                result['status'] = 'invalid_worker_result'
        result['end_to_end_seconds'] = elapsed
    validate_result(result, job, cfg_hash, manifest)
    write(result_path, result, freeze=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('dev', 'test'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    run = OUTPUT / f'oracle_{args.split}'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '.oracle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        labels, items, selection, manifest = prepare(args.split)
        if args.split == 'test' and not args.prepare_only:
            dev = load(OUTPUT / 'oracle_dev/summary.json')
            assert dev['complete'] and dev['dev_binding_and_tokens_verified'], 'Development inference must pass first'
            assert dev['manifest']['coordinator_sha256'] == manifest['coordinator_sha256']
        write(OUTPUT / ('oracle_selection.json' if args.split == 'test' else 'oracle_dev_selection.json'), selection, freeze=True)
        write(run / 'labels.json', labels, freeze=True)
        write(run / 'manifest.json', manifest, freeze=True)
        cfg_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        print(json.dumps({'split': args.split, 'prepared': len(items), 'decks': selection['deck_count'],
                          'prepare_only': args.prepare_only}), flush=True)
        if args.prepare_only:
            return
        committed = []
        hashes = {}
        known = load(run / 'result_hashes.json') if (run / 'result_hashes.json').exists() else {}
        for job in items:
            q = str(job['qa_id'])
            if q in known:
                assert digest(run / 'items' / q / 'result.json') == known[q], q
            result = run_item(run, job, cfg_hash, manifest, lock.fileno())
            committed.append(result)
            hashes[q] = digest(run / 'items' / q / 'result.json')
            write(run / 'result_hashes.json', {**known, **hashes})
            progress = {'target': len(items), 'completed': len(committed), 'complete': len(committed) == len(items),
                        'status_counts': dict(Counter(row['status'] for row in committed))}
            write(run / 'progress.json', progress)
            print(json.dumps({'qa_id': q, 'status': result['status'], **progress}), flush=True)
        write(run / 'predictions.json', committed, freeze=True)
        summary = {**progress, 'manifest': manifest, 'metrics': score(labels, committed),
                   'dev_binding_and_tokens_verified': args.split == 'dev' and all(
                       row['status'] in ('ok', 'parse_error') for row in committed)}
        write(run / 'summary.json', summary, freeze=True)
        if args.split == 'dev' and not summary['dev_binding_and_tokens_verified']:
            raise RuntimeError('Development run did not verify all image/token observations')


if __name__ == '__main__':
    main()
