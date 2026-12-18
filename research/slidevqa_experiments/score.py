"""Call unmodified official metric functions with explicit qa_id alignment."""
import argparse
import importlib.util
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('slidevqa_official', WORK / 'vendor/SlideVQA-main/evaluate.py')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def keyed(rows):
    result = {}
    for row in rows:
        key = str(row['qa_id'])
        if key in result:
            raise ValueError(f'Duplicate qa_id: {key}')
        result[key] = row
    return result


def score(labels, predictions):
    gts, supplied = keyed(labels), keyed(predictions)
    if not gts:
        raise ValueError('Empty evaluation scope')
    unexpected = set(supplied) - set(gts)
    if unexpected:
        raise ValueError(f'Unexpected prediction IDs: {sorted(unexpected)}')
    preds, missing, failures = {}, [], []
    for key in gts:
        if key not in supplied:
            missing.append(key)
        row = supplied.get(key, {})
        if row.get('status', 'ok') != 'ok':
            failures.append(key)
            row = {}
        answer = row.get('answer_parsed', row.get('answer', ''))
        evidence = row.get('predicted_evidence_pages', row.get('evidence_pages', []))
        if not isinstance(answer, str) or not isinstance(evidence, list) or any(type(p) is not int or not 1 <= p <= 20 for p in evidence) or len(set(evidence)) != len(evidence):
            raise ValueError(f'Invalid prediction format for {key}')
        preds[key] = {'answer': answer, 'evidence_pages': sorted(evidence)}
    # Evidence EM in the original function compares lists. Canonicalize sets on both sides.
    gts = {key: {**r, 'evidence_pages': sorted(r['evidence_pages'])} for key, r in gts.items()}
    qa = official.evaluate_f1_em_qa(gts, preds)
    es = official.evaluate_f1_em_es(gts, preds)
    main = official.evaluate_f1_em_main(qa, es)
    return {'target_count': len(gts), 'supplied_count': len(supplied), 'missing_ids': missing,
        'failed_ids': failures, 'QA': {k: qa[k] for k in ('F1', 'EM')},
        'Evidence': {k: es[k] for k in ('F1', 'EM')}, 'Main': main}


def read(path):
    text = Path(path).read_text()
    return json.loads(text) if text.lstrip().startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = score(read(args.labels), read(args.predictions))
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
