"""Align predictions with source evidence."""
import argparse
import json
from pathlib import Path
from prepare import WORK, RESULTS, save
from score import read, keyed, score

parser=argparse.ArgumentParser()
parser.add_argument('--labels',required=True)
parser.add_argument('--run',action='append',required=True)
parser.add_argument('--split',choices=['dev','test'],required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
labels=read(args.labels)
truth=keyed(labels)
runs={name:keyed(read(RESULTS/name/'predictions.json')) for name in args.run}
assert all(set(rows)==set(truth) for rows in runs.values()), 'Case set must have complete aligned predictions'
cases=[]
for label in labels:
    key=str(label['qa_id']);deck=label['deck_name']
    conditions={}
    for name,rows in runs.items():
        result=rows[key]
        selected=set(result['selected_pages']);gold=set(label['evidence_pages'])
        conditions[name]={'run_id':name,'condition':result['condition'],'status':result['status'],
            'answer_raw':result['answer_raw'],'answer_parsed':result['answer_parsed'],
            'selected_pages':result['selected_pages'],'predicted_evidence_pages':result['predicted_evidence_pages'],
            'annotated_evidence_recall':len(selected&gold)/len(gold),'annotated_evidence_complete':gold<=selected,
            'official_metrics':score([label],[result]),'source_result':str(RESULTS/name/'items'/key/'result.json')}
    cases.append({'qa_id':label['qa_id'],'deck_id':deck,'question':label['question'],'standard_answer':label['answer'],
        'annotated_evidence_pages':label['evidence_pages'],'arithmetic_expression':label['arithmetic_expression'],
        'conditions':conditions,'images':{str(p):str(WORK/'images'/args.split/deck/f'{p:02d}.jpg') for p in range(1,21)},
        'ocr_records':{str(p):str(WORK/'ocr/apple_vision_rev3'/args.split/deck/f'{p:02d}.json') for p in range(1,21)},
        'review_status':'unreviewed; labels are official annotations, not verified necessary evidence',
        'page_facts':{},'derivation':None,'manual_error_categories':[],'manual_judgment_basis':None})
save(Path(args.output),{'scope':'All questions in declared scope, including correct and failed cases; no outcome-based selection',
    'human_review':'Not performed; no human judgments or causal error attribution implied','cases':cases})
print(json.dumps({'case_count':len(cases),'runs':args.run,'output':args.output}))
