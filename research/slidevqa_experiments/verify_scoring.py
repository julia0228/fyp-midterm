"""Check scorer behavior on small fixtures."""
import json
from prepare import RESULTS, save
from score import score

labels = [dict(qa_id=1, question='Name colors?', answer='red blue', evidence_pages=[1, 2])]
cases = {}
for name, answer, pages, expected in [
    ('correct', 'red blue', [2, 1], (1., 1., 1.)),
    ('partial', 'red', [1], (2/3, 2/3, 2/5)),
    ('wrong', 'green', [3], (0., 0., 0.)),
]:
    result = score(labels, [dict(qa_id=1, answer=answer, evidence_pages=pages)])
    assert all(abs(result[k]['F1'] - e) < 1e-12 for k, e in zip(('QA', 'Evidence', 'Main'), expected))
    cases[name] = result
cases['missing'] = score(labels, [])
assert cases['missing']['Main']['EM'] == 0 and cases['missing']['missing_ids'] == ['1']
cases['failure'] = score(labels, [dict(qa_id=1, status='timeout', answer='red blue', evidence_pages=[1, 2])])
assert cases['failure']['QA']['EM'] == 0
two = labels + [dict(qa_id=2, question='Name colors?', answer='green', evidence_pages=[3])]
preds = [dict(qa_id=2, answer='green', evidence_pages=[3]), dict(qa_id=1, answer='red blue', evidence_pages=[1, 2])]
assert score(two, preds)['Main']['EM'] == 1
for invalid in ([preds[0], preds[0]], [dict(qa_id=9, answer='', evidence_pages=[])], [dict(qa_id=1, answer='red', evidence_pages=[21])]):
    try:
        score(labels, invalid)
    except ValueError:
        continue
    raise AssertionError('Invalid record accepted')
save(RESULTS / 'scoring_checks.json', {'status': 'passed', 'cases': cases, 'alignment_duplicate_unexpected_invalid_page_checks': 'passed', 'scope': 'Synthetic verification only, not model results'})
print('Scoring checks passed')
