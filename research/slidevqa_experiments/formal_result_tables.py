"""Summarize complete test runs."""
import hashlib
import json

from prepare import RESULTS, OFFICIAL, read_rows, save


def main():
    protocol_file = RESULTS / 'locked_protocol_v2_1.json'
    protocol = json.loads(protocol_file.read_text())
    protocol_sha = hashlib.sha256(protocol_file.read_bytes()).hexdigest()
    expected = {str(row['qa_id']) for row in read_rows(OFFICIAL / 'annotations/qa/test.jsonl')}
    assert len(expected) == 2215
    summaries = {}
    sources = [protocol_file]
    for condition, name in protocol['run_names'].items():
        run = RESULTS / name
        summary_file = run / 'summary.json'
        if not summary_file.exists():
            raise SystemExit(f'Awaiting complete {condition} summary; no final tables written.')
        summary = json.loads(summary_file.read_text())
        assert summary['complete'] and summary['completed'] == summary['target_count'] == len(expected)
        predictions = json.loads((run / 'predictions.json').read_text())
        assert len(predictions) == len(expected)
        assert {str(row['qa_id']) for row in predictions} == expected
        manifest = json.loads((run / 'manifest.json').read_text())
        assert manifest['protocol_sha256'] == protocol_sha
        config_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        assert all(row['config_hash'] == config_hash for row in predictions)
        assert summary['official_metrics']['target_count'] == len(expected)
        assert not summary['official_metrics']['missing_ids']
        summaries[condition] = summary
        sources.extend([summary_file, run / 'predictions.json', run / 'manifest.json'])

    paired_file = RESULTS / 'formal_v2_paired_statistics.json'
    costs_file = RESULTS / 'formal_v2_cost_report.json'
    coverage_file = RESULTS / 'retrieval_descriptive_audit.json'
    for file in [paired_file, costs_file, coverage_file]:
        if not file.exists():
            raise SystemExit(f'Awaiting {file.name}; no final tables written.')
    paired = json.loads(paired_file.read_text())
    costs = json.loads(costs_file.read_text())
    coverage = json.loads(coverage_file.read_text())
    assert paired['qa_count'] == len(expected) and paired['deck_count'] == 400
    assert paired['seed'] == protocol['statistics_seed']
    assert paired['replicates'] == protocol['bootstrap_replicates']
    assert paired['a'].endswith(protocol['run_names']['Full20'])
    assert paired['b'].endswith(protocol['run_names']['RetrieveK'])
    assert costs['protocol_sha256'] == protocol_sha
    sources.extend([paired_file, costs_file, coverage_file])
    rows = []
    for condition in ('Full20', 'RetrieveK'):
        summary = summaries[condition]
        failures = len(expected) - summary['status_counts'].get('ok', 0)
        metrics = summary['official_metrics']
        row = {'condition': condition, 'qa_count': len(expected), 'failure_count': failures,
               'failure_rate': failures / len(expected), 'status_counts': summary['status_counts'],
               'qa_em': metrics['QA']['EM'], 'qa_f1': metrics['QA']['F1'],
               'evidence_em': metrics['Evidence']['EM'], 'evidence_f1': metrics['Evidence']['F1'],
               'main_em': metrics['Main']['EM'], 'main_f1': metrics['Main']['F1'],
               'successful_execution_metrics_separate': summary['successful_execution_metrics'],
               'costs': costs['conditions'][condition]}
        row['candidate_coverage'] = coverage['test_locked_k4']['4'] if condition == 'RetrieveK' else {
            'qa_count': len(expected), 'evidence_recall_macro': 1.0, 'complete_coverage': 1.0,
            'note': 'All20 pages provided; candidate coverage is distinct from predicted evidence accuracy.'}
        rows.append(row)
    output = {
        'scope': 'Complete official test, 2215 questions, 400 decks; local pinned MLX configuration',
        'metric_units': 'Fractions in [0,1]; multiply by100 for percentages. Failures score zero in the full denominator.',
        'primary_baseline_table': rows,
        'paired_difference_table': {'direction': 'RetrieveK minus Full20', 'statistics': paired},
        'diagnostic_table': {'status': 'not_run_dependency_skipped', 'scores': None,
            'reason': 'Human verification/confirmation skipped per user instruction; no human-verified necessary-evidence subset. Assistant visual notes are provisional and do not replace this gate.'},
        'budget_method_table': {'status': 'conditional_not_run', 'scores': None,
            'reason': 'Necessary-evidence diagnostic prerequisite not established; no supported Complement/Neighbor method claim.'},
        'by_official_group': {condition: summary['by_group'] for condition, summary in summaries.items()},
        'limitations': [
            'Single4-bit model on one local device; no broad generalization claim.',
            'OCR retrieval may miss visual evidence; original evidence annotations may not exhaust valid supporting pages.',
            'No human-verified necessary-evidence diagnosis or controlled distractor conclusions.',
            'Full20 versus RetrieveK changes both evidence availability and context size; a score gap alone is not causal evidence of retrieval failure.',
        ],
        'source_sha256': {str(file.relative_to(RESULTS)): hashlib.sha256(file.read_bytes()).hexdigest() for file in sources},
    }
    save(RESULTS / 'formal_v2_result_tables.json', output)
    print(json.dumps({'complete_test_tables': True, 'output': str(RESULTS / 'formal_v2_result_tables.json')}))


if __name__ == '__main__':
    main()
