"""Score completed runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from prepare import RESULTS, save
from score import score, read

parser=argparse.ArgumentParser()
parser.add_argument('run_name')
parser.add_argument('--labels',default='pilot_labels.json')
args=parser.parse_args()
run=RESULTS/args.run_name
manifest=json.loads((run/'manifest.json').read_text())
labels=read(RESULTS/args.labels)
label_by_id={str(r['qa_id']):r for r in labels}
assert len(label_by_id)==len(labels)
assert set(map(str,manifest['qa_ids']))==set(label_by_id)
rows=[json.loads(p.read_text()) for p in sorted((run/'items').glob('*/result.json'))]
assert len({str(r['qa_id']) for r in rows})==len(rows)
assert all(str(r['qa_id']) in label_by_id for r in rows)
complete=len(rows)==len(labels)
save(run/'predictions.json',rows)
metrics=score(labels,rows) if complete else None
groups={}
if complete:
    for name, key in [('evidence_count',lambda r:len(r['evidence_pages'])),
                      ('evidence_span',lambda r:max(r['evidence_pages'])-min(r['evidence_pages'])),
                      ('reasoning_type',lambda r:r.get('reasoning_type',r.get('resoning_type','NOT_PROVIDED'))),
                      ('answer_type',lambda r:r.get('answer_type','NOT_PROVIDED'))]:
        groups[name]={}
        for value in sorted({key(r) for r in labels}):
            subset=[r for r in labels if key(r)==value];ids={str(r['qa_id']) for r in subset}
            groups[name][str(value)]=score(subset,[r for r in rows if str(r['qa_id']) in ids])
def distribution(key):
    values=[r[key] for r in rows if isinstance(r.get(key),(int,float))]
    return {'count':len(values),'mean':statistics.mean(values) if values else None,
            'median':statistics.median(values) if values else None,'max':max(values) if values else None,
            'total':sum(values)}
successful_ids={str(r['qa_id']) for r in rows if r['status']=='ok'}
successful_metrics=score([r for r in labels if str(r['qa_id']) in successful_ids],
    [r for r in rows if str(r['qa_id']) in successful_ids]) if complete and successful_ids else None
summary={'run_id':args.run_name,'scope':manifest['scope'],'complete':complete,
    'target_count':len(labels),'completed':len(rows),'pending':len(labels)-len(rows),
    'status_counts':dict(Counter(r['status'] for r in rows)),'official_metrics':metrics,
    'successful_execution_metrics':successful_metrics,
    'by_group':groups,'costs':{k:distribution(k) for k in ('end_to_end_seconds','answer_generation_seconds',
        'preprocess_seconds','model_load_seconds','input_tokens','visual_tokens','generation_tokens','mlx_peak_memory_bytes')},
    'notes':['Development pilot scores are not official test performance; see the declared scope for this run.',
        'MLX allocator peak excludes some process/system memory. Fresh model load included per-question.',
        'Any concurrent OCR or download during pilot can affect latency; formal cost comparison must control background work.']}
save(run/'summary.json',summary)
print(json.dumps({k:summary[k] for k in ('run_id','complete','target_count','completed','status_counts','official_metrics')},ensure_ascii=False))
