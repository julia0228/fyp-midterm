"""Full official test evaluation after a separately locked development protocol."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare import WORK, RESULTS, OFFICIAL, frozen, save, read_rows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--condition',choices=['Full20','RetrieveK'],required=True)
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--retrieval-file',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    worker_name=protocol.get('inference_worker','run_full20.py')
    assert worker_name in {'run_full20.py','run_labeled.py'}
    worker_path=WORK/worker_name
    assert protocol['status']=='locked_after_development_pilot'
    assert protocol['test_scope']=='full_official_test'
    for name,sha in protocol['code_sha256'].items():
        assert digest(WORK/name)==sha, f'Protocol code changed: {name}'
    assert digest(RESULTS/'image_audit_test.json')==protocol['test_image_audit_sha256']
    payload_path=RESULTS/'test_payloads_v2.json'
    labels=read_rows(OFFICIAL/'annotations/qa/test.jsonl')
    assert len(labels)==2215 and len({r['qa_id'] for r in labels})==2215
    # Evaluation-side preparation; the inference subprocess sees only this payload.
    payloads=[{k:r[k] for k in ('qa_id','deck_name','question')} for r in labels]
    frozen(payload_path,payloads)
    del labels
    retrieval=None
    if args.condition=='RetrieveK':
        assert args.retrieval_file, 'RetrieveK requires a fixed, label-free index'
        retrieval=json.loads(args.retrieval_file.read_text())
        assert set(retrieval['items'])=={str(r['qa_id']) for r in payloads}
        for item in retrieval['items'].values():
            assert sorted(item['ranking'])==list(range(1,21))
    cfg={**protocol['settings'],'scope':'Full official SlideVQA test, 2215 QA / 400 decks; declared local MLX settings',
        'condition':args.condition,'qa_ids':[r['qa_id'] for r in payloads],
        'protocol_sha256':digest(args.protocol),'coordinator_sha256':digest(__file__),
        'worker_sha256':digest(worker_path),
        'retrieval_sha256':digest(args.retrieval_file) if args.retrieval_file else None,
        'k':protocol['retrieve_k'] if retrieval else 20,
        'resume_policy':'Completed result immutable. Prior attempt without committed result becomes interrupted failure; never retry automatically.'}
    run=RESULTS/args.run_name
    frozen(run/'manifest.json',cfg)
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    image_audit=json.loads((RESULTS/'image_audit_test.json').read_text())
    image_hashes={(row['deck_id'],row['page']):row['sha256'] for row in image_audit['pages']}
    checked_images=set()
    preflight_started=time.perf_counter()
    jobs=[]
    for row in payloads:
        selected=list(range(1,21)) if retrieval is None else sorted(retrieval['items'][str(row['qa_id'])]['ranking'][:cfg['k']])
        images=[WORK/'images/test'/row['deck_name']/f'{page:02d}.jpg' for page in selected]
        assert all(p.exists() for p in images)
        for page,image in zip(selected,images):
            key=(row['deck_name'],page)
            if key not in checked_images:
                assert digest(image)==image_hashes[key], f'Image bytes differ from audited official data: {key}'
                checked_images.add(key)
        jobs.append({**row,'selected_pages':selected,'images':list(map(str,images))})
    with (run/'preflight_checks.jsonl').open('a') as log:
        log.write(json.dumps({'unix_time':time.time(),'prepare_only':args.prepare_only,'unique_images_checked':len(checked_images),
            'qa_count':len(jobs),'seconds':time.perf_counter()-preflight_started,'config_hash':cfg_hash})+'\n')
    if args.prepare_only:
        print(json.dumps({'prepared':len(jobs),'condition':args.condition,'inference_started':False}),flush=True)
        return
    lock=run/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    completed={}
    try:
        for job in jobs:
            folder=run/'items'/str(job['qa_id']);folder.mkdir(parents=True,exist_ok=True)
            result_path=folder/'result.json'
            if result_path.exists():
                result=json.loads(result_path.read_text())
                assert result['config_hash']==cfg_hash
                completed[job['qa_id']]=result
                continue
            base={'run_id':args.run_name,'qa_id':job['qa_id'],'deck_id':job['deck_name'],
                'condition':args.condition,'selected_pages':job['selected_pages'],'predicted_evidence_pages':[],
                'evidence_pages':[],'answer_raw':'','answer_parsed':'','config_hash':cfg_hash}
            attempt=folder/'attempt.json'
            started=time.perf_counter()
            if attempt.exists():
                result={**base,'status':'interrupted','error':'A prior attempt exists without a committed result; counted as failure, no retry.'}
            else:
                save(folder/'payload.json',job)
                save(attempt,{'config_hash':cfg_hash,'started_unix':time.time(),'attempt_number':1})
                raw=folder/'worker_result.json'
                with (folder/'worker.log').open('w') as log:
                    try:
                        process=subprocess.run([sys.executable,str(worker_path),'--worker',str(folder/'payload.json'),str(run/'manifest.json'),str(raw)],
                            stdout=log,stderr=log,timeout=cfg['timeout_seconds'])
                        status='backend_error' if process.returncode else 'missing_result'
                    except subprocess.TimeoutExpired:
                        status='timeout'
                if status=='backend_error':
                    error_text=(folder/'worker.log').read_text().lower()
                    if any(marker in error_text for marker in ('out of memory','failed to allocate','resource exhausted')):
                        status='resource_limit'
                result={**json.loads(raw.read_text()),**{k:base[k] for k in ('run_id','config_hash')}} if raw.exists() else {**base,'status':status}
            result['end_to_end_seconds']=time.perf_counter()-started
            temporary=folder/'result.pending.json'
            save(temporary,result)
            temporary.replace(result_path)
            completed[job['qa_id']]=result
            progress={'condition':args.condition,'target_count':2215,'completed':len(completed),
                'pending':2215-len(completed),'status_counts':dict(Counter(r['status'] for r in completed.values())),
                'complete':len(completed)==2215,'official_metrics':None}
            save(run/'progress.json',progress)
            print(json.dumps({'qa_id':job['qa_id'],'status':result['status'],'completed':len(completed),'target':2215,'seconds':result['end_to_end_seconds']}),flush=True)
        save(run/'predictions.json',list(completed.values()))
        subprocess.run([sys.executable,str(WORK/'summarize_run.py'),args.run_name,'--labels',str(OFFICIAL/'annotations/qa/test.jsonl')],check=True)
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
