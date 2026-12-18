"""Serial full-test preprocessing, Retrieve4, Full20, and paired evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare import WORK, RESULTS, OFFICIAL, frozen, save, read_rows

parser=argparse.ArgumentParser()
parser.add_argument('--protocol',type=Path,required=True)
args=parser.parse_args()
protocol=json.loads(args.protocol.read_text())
assert protocol['status']=='locked_after_development_pilot'
for name,sha in protocol['code_sha256'].items():
    assert hashlib.sha256((WORK/name).read_bytes()).hexdigest()==sha, f'Protocol code changed: {name}'
payloads=[{k:row[k] for k in ('qa_id','deck_name','question')} for row in read_rows(OFFICIAL/'annotations/qa/test.jsonl')]
assert len(payloads)==2215
frozen(RESULTS/'test_payloads_v2.json',payloads)
status_path=RESULTS/'formal_pipeline_status.json'
events=RESULTS/'formal_pipeline_events.jsonl'


def phase(name,command):
    started=time.perf_counter()
    save(status_path,{'phase':name,'status':'running','pid':os.getpid(),'started_unix':time.time(),
        'protocol':str(args.protocol),'target_qa_count':2215})
    print(json.dumps({'phase':name,'status':'running','pid':os.getpid()}),flush=True)
    try:
        subprocess.run(command,check=True)
    except BaseException as error:
        save(status_path,{'phase':name,'status':'stopped_with_error','pid':os.getpid(),'error':str(error),
            'note':'No automatic process restart or prediction retry.'})
        raise
    with events.open('a') as log:
        log.write(json.dumps({'phase':name,'status':'complete','seconds':time.perf_counter()-started,'unix_time':time.time()})+'\n')


index='retrieval_test_fixed_v2.json'
assert hashlib.sha256((RESULTS/index).read_bytes()).hexdigest()==json.loads((RESULTS/protocol['run_names']['RetrieveK']/'manifest.json').read_text())['retrieval_sha256'], 'Frozen retrieval index changed'
# Reuse completed OCR/index and original preprocessing costs; do not overwrite them on resume.
for condition in ('RetrieveK','Full20'):
    command=[sys.executable,str(WORK/'formal_eval.py'),'--protocol',str(args.protocol),
        '--condition',condition,'--run-name',protocol['run_names'][condition]]
    if condition=='RetrieveK':
        command.extend(['--retrieval-file',str(RESULTS/index)])
    phase(f'preflight_{condition}',command+['--prepare-only'])
    phase(f'inference_{condition}',command)
reference=RESULTS/protocol['run_names']['Full20']
comparison=RESULTS/protocol['run_names']['RetrieveK']
labels=OFFICIAL/'annotations/qa/test.jsonl'
phase('paired_deck_bootstrap',[sys.executable,str(WORK/'paired_statistics.py'),'--labels',str(labels),
    '--a',str(reference),'--b',str(comparison),'--seed',str(protocol['statistics_seed']),
    '--replicates',str(protocol['bootstrap_replicates']),'--output',str(RESULTS/'formal_v2_paired_statistics.json')])
phase('case_bundle',[sys.executable,str(WORK/'build_cases.py'),'--labels',str(labels),
    '--run',protocol['run_names']['Full20'],'--run',protocol['run_names']['RetrieveK'],
    '--split','test','--output',str(RESULTS/'formal_v2_cases.json')])
save(status_path,{'phase':'formal_baselines_complete','status':'complete','pid':os.getpid(),
    'target_qa_count':2215,'next':'Review complete results, costs, failures, cases and any conditional diagnostic work; this flag is not whole-project completion.'})
print(json.dumps({'phase':'formal_baselines_complete','status':'complete'}),flush=True)
