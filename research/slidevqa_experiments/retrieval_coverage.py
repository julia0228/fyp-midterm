"""Measure annotated evidence coverage after ranking is fixed."""

import json
from statistics import mean

from prepare import OFFICIAL, RESULTS, read_rows, save


def main():
    labels = read_rows(OFFICIAL / 'annotations/qa/test.jsonl')
    rankings = json.loads((RESULTS / 'retrieval_test_fixed_v2.json').read_text())['items']
    if set(rankings) != {str(row['qa_id']) for row in labels}:
        raise ValueError('The fixed ranking must cover the complete test split')

    recall, covered, multi = [], [], []
    for row in labels:
        evidence = set(row['evidence_pages'])
        ranking = rankings[str(row['qa_id'])]['ranking']
        if sorted(ranking) != list(range(1, 21)) or not evidence:
            raise ValueError(f"Invalid ranking or labels for {row['qa_id']}")
        selected = set(ranking[:4])
        recall.append(len(evidence & selected) / len(evidence))
        covered.append(evidence <= selected)
        if len(evidence) > 1:
            multi.append(covered[-1])
    save(RESULTS / 'retrieval_descriptive_audit.json', {'test_locked_k4': {'4': {
        'qa_count': len(labels),
        'evidence_recall_macro': mean(recall),
        'complete_coverage': mean(covered),
        'multi_evidence_count': len(multi),
        'multi_evidence_complete_coverage': mean(multi),
    }}})


if __name__ == '__main__':
    main()
