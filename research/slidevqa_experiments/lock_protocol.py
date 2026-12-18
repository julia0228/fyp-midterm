"""Bind the experiment settings to this checkout and its prepared data."""

import hashlib
import json

from prepare import OFFICIAL, RESULTS, WORK, frozen, read_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    protocol = load(WORK / 'config/protocol.json')
    settings = protocol['settings']
    annotations = OFFICIAL / 'annotations/qa/test.jsonl'
    if digest(annotations) != protocol['test_annotations_sha256']:
        raise ValueError('Unexpected SlideVQA test annotations')
    if digest(OFFICIAL / 'evaluate.py') != protocol.pop('upstream_evaluate_sha256'):
        raise ValueError('Unexpected SlideVQA scorer')

    audit_path = RESULTS / 'image_audit_test.json'
    audit = load(audit_path)
    if (audit['missing_qa_ids'] or audit['label_mismatches']
            or audit['qa_checked'] != protocol['test_qa_count']
            or audit['decks_exported'] != protocol['test_deck_count']
            or audit['image_count'] != protocol['test_deck_count'] * 20):
        raise ValueError('Export the complete audited test split first')
    dataset = load(RESULTS / 'hf_dataset_manifest.json')
    if dataset['revision'] != settings['dataset_revision']:
        raise ValueError('Unexpected SlideVQA dataset revision')

    model = load(WORK.parent / 'pptbench_reproduction/results/model_snapshot.json')
    if any(model[key] != settings['model'][key] for key in ('model_id', 'revision', 'versions')):
        raise ValueError('Unexpected model revision or MLX environment')
    settings['model']['snapshot_path'] = model['snapshot_path']
    protocol['test_image_audit_sha256'] = digest(audit_path)
    protocol['code_sha256'] = {name: digest(WORK / name) for name in protocol.pop('code_files')}

    frozen(RESULTS / 'test_labels.json', read_rows(annotations))
    path = RESULTS / 'locked_protocol_v2_1.json'
    frozen(path, protocol)
    print(path)


if __name__ == '__main__':
    main()
