"""Summarize full-test run costs."""
import hashlib
import json
from pathlib import Path
import statistics

from prepare import WORK, RESULTS, OFFICIAL, save, read_rows


def distribution(values):
    return {
        'count': len(values),
        'total': sum(values),
        'mean': statistics.mean(values) if values else None,
        'median': statistics.median(values) if values else None,
        'max': max(values) if values else None,
    }


def observed_costs(rows, keys):
    # Interrupted results contain resume bookkeeping, not original inference time.
    observed = [row for row in rows if row['status'] != 'interrupted']
    measured = {key: distribution([row[key] for row in observed
                                  if isinstance(row.get(key), (int, float))])
                for key in keys}
    latency_rows = [row for row in observed
                    if isinstance(row.get('end_to_end_seconds'), (int, float))]
    return measured, latency_rows


def main():
    protocol_path = RESULTS / 'locked_protocol_v2_1.json'
    protocol = json.loads(protocol_path.read_text())
    labels = read_rows(OFFICIAL / 'annotations/qa/test.jsonl')
    expected = {str(row['qa_id']) for row in labels}
    assert len(labels) == len(expected) == 2215
    deck_counts = {}
    for row in labels:
        deck_counts[row['deck_name']] = deck_counts.get(row['deck_name'], 0) + 1
    runs = {}
    for condition, name in protocol['run_names'].items():
        run = RESULTS / name
        paths = list((run / 'items').glob('*/result.json'))
        if len(paths) != len(expected):
            raise SystemExit(f'Awaiting complete {condition}: {len(paths)}/{len(expected)}; no final cost report written.')
        rows = [json.loads(p.read_text()) for p in paths]
        assert {str(row['qa_id']) for row in rows} == expected
        manifest = json.loads((run / 'manifest.json').read_text())
        config_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        assert all(row['config_hash'] == config_hash for row in rows)
        assert manifest['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        runs[condition] = (run, rows)

    ocr_root = WORK / 'ocr/apple_vision_rev3/test'
    ocr = {}
    for deck in deck_counts:
        cost = json.loads((ocr_root / deck / 'cost.json').read_text())
        assert cost['pages_processed'] == 20
        ocr[deck] = cost['ocr_process_seconds']
    ranking = json.loads((RESULTS / 'retrieval_test_fixed_v2_cost.json').read_text())
    assert set(ranking) == expected
    output = {
        'scope': 'Complete official test, 2215 QA /400 decks, two frozen baseline runs',
        'protocol_sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        'ocr_deck_process_seconds': distribution(list(ocr.values())),
        'bm25_query_seconds': distribution(list(ranking.values())),
        'conditions': {},
        'notes': [
            'All committed failures remain in latency distributions when measured; missing resource measurements are counted separately.',
            'Interrupted attempts have unknown original inference cost. Resume bookkeeping is excluded from measured costs; measured totals are incomplete subtotals when observations are missing.',
            'Frozen run summaries retain raw bookkeeping values; this evaluation-side cost report excludes them without modifying predictions or frozen summaries.',
            'Completed phase events after a resume cover the resumed segment only; they do not recover unknown work from an interrupted phase.',
            'Per-question wall time includes a fresh model process/load. MLX peak is allocator memory, not process/system memory.',
            'First-processing cost amortizes each deck OCR process once across all evaluated questions in that deck, plus one BM25 query per question.',
            'OCR-cache reuse includes query ranking; full ranking-cache reuse uses recorded answer-pipeline time only.',
            'Amortized times are accounting sums from separate serial stages, not direct measurements of a combined request.',
            'Coordinator preflight, index/cache I/O, Python orchestration and report generation overhead are separate from these per-question sums; phase wall times are preserved below.',
        ],
    }
    keys = ('end_to_end_seconds', 'answer_generation_seconds', 'model_load_seconds',
            'preprocess_seconds', 'input_tokens', 'visual_tokens', 'generation_tokens',
            'mlx_peak_memory_bytes', 'model_calls')
    for condition, (run, rows) in runs.items():
        measured, latency_rows = observed_costs(rows, keys)
        interrupted = [row for row in rows if row['status'] == 'interrupted']
        report = {
            'target_count': len(expected),
            'model_attempt_records': len(list((run / 'items').glob('*/attempt.json'))),
            'measured': measured,
            'missing_measurement_counts': {key: len(rows) - measured[key]['count'] for key in keys},
            'interrupted_attempt_count': len(interrupted),
            'unknown_answer_latency_count': len(rows) - len(latency_rows),
            'cost_totals_complete': len(latency_rows) == len(rows),
            'interrupted_resume_bookkeeping_seconds': distribution([
                row['end_to_end_seconds'] for row in interrupted
                if isinstance(row.get('end_to_end_seconds'), (int, float))]),
            'preflight_checks': [json.loads(line) for line in (run / 'preflight_checks.jsonl').read_text().splitlines()],
        }
        if condition == 'RetrieveK':
            first = [row['end_to_end_seconds'] + ocr[row['deck_id']] / deck_counts[row['deck_id']] + ranking[str(row['qa_id'])] for row in latency_rows]
            cached_ocr = [row['end_to_end_seconds'] + ranking[str(row['qa_id'])] for row in latency_rows]
            report['first_processing_amortized_seconds'] = distribution(first)
            report['ocr_cache_reuse_seconds'] = distribution(cached_ocr)
            report['ocr_and_ranking_cache_reuse_seconds'] = measured['end_to_end_seconds']
            report['full_preprocessing_plus_known_answer_seconds'] = (
                sum(ocr.values()) + sum(ranking.values())
                + measured['end_to_end_seconds']['total'])
        output['conditions'][condition] = report
    output['completed_pipeline_phases'] = [json.loads(line) for line in (RESULTS / 'formal_pipeline_events.jsonl').read_text().splitlines()]
    save(RESULTS / 'formal_v2_cost_report.json', output)
    print(json.dumps({'complete': True, 'output': str(RESULTS / 'formal_v2_cost_report.json')}))


if __name__ == '__main__':
    main()
