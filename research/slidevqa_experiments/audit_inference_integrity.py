"""Check saved inference records."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path

from prepare import WORK, RESULTS, save


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', choices=['RetrieveK', 'Full20'], required=True)
    args = parser.parse_args()
    protocol_file = RESULTS / 'locked_protocol_v2_1.json'
    protocol = read(protocol_file)
    run = RESULTS / protocol['run_names'][args.condition]
    manifest = read(run / 'manifest.json')
    config_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    assert manifest['protocol_sha256'] == digest(protocol_file)
    expected = set(map(str, manifest['qa_ids']))
    assert len(expected) == len(manifest['qa_ids']) == 2215
    for name, sha in protocol['code_sha256'].items():
        assert digest(WORK / name) == sha, f'Frozen source changed: {name}'
    inputs = {str(row['qa_id']): row for row in read(RESULTS / 'test_payloads_v2.json')}
    assert set(inputs) == expected
    retrieval = None
    if args.condition == 'RetrieveK':
        index_file = RESULTS / 'retrieval_test_fixed_v2.json'
        assert digest(index_file) == manifest['retrieval_sha256']
        retrieval = read(index_file)['items']
    paths = sorted((run / 'items').glob('*/result.json'))
    rows = []
    hashes = {}
    observable_count = 0
    for path in paths:
        row = read(path)
        qa = str(row['qa_id'])
        assert qa in expected and qa not in hashes
        assert row['config_hash'] == config_hash and row['condition'] == args.condition
        selected = sorted(retrieval[qa]['ranking'][:manifest['k']]) if retrieval else list(range(1, 21))
        assert row['selected_pages'] == selected
        payload = read(path.parent / 'payload.json')
        assert set(payload) == {'qa_id', 'deck_name', 'question', 'selected_pages', 'images'}
        assert all(payload[key] == inputs[qa][key] for key in ('qa_id', 'deck_name', 'question'))
        assert payload['selected_pages'] == selected
        assert payload['images'] == [str(WORK / 'images/test' / payload['deck_name'] / f'{page:02d}.jpg') for page in selected]
        attempt = read(path.parent / 'attempt.json')
        assert attempt['config_hash'] == config_hash and attempt['attempt_number'] == 1
        if row['status'] in ('ok', 'parse_error'):
            assert len(row['image_grid_thw']) == len(selected)
            assert row['input_tokens'] == row['reported_prompt_tokens']
            assert row['input_tokens'] + manifest['max_tokens'] <= manifest['total_token_limit']
            assert row['model_calls'] == 1
            observable_count += 1
        hashes[qa] = digest(path)
        rows.append(row)
    previous_file = run / 'integrity_result_hashes.json'
    previous_count = 0
    if previous_file.exists():
        previous_hashes = read(previous_file)
        previous_count = len(previous_hashes)
        for qa, sha in previous_hashes.items():
            assert hashes.get(qa) == sha, f'Previously audited committed result changed or disappeared: {qa}'
    output = {
        'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scope': 'Operational integrity only; no answer scores or inferred human validation',
        'target_count': len(expected), 'committed_count': len(rows),
        'complete': set(hashes) == expected,
        'status_counts': dict(Counter(row['status'] for row in rows)),
        'config_hash': config_hash,
        'payloads_contain_only_allowed_fields': True,
        'selected_pages_match_frozen_policy': True,
        'input_image_and_token_observations_checked': observable_count,
        'records_without_success_or_parse_observations': len(rows) - observable_count,
        'one_recorded_attempt_each': True,
        'previously_audited_count': previous_count,
        'previously_audited_result_hashes_unchanged': True if previous_count else None,
        'frozen_source_hashes_unchanged': len(protocol['code_sha256']),
        'auditor_sha256': digest(Path(__file__)),
    }
    save(previous_file, hashes)
    save(run / 'integrity_audit_latest.json', output)
    print(json.dumps(output))


if __name__ == '__main__':
    main()
