"""Run inference with explicit image page IDs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare import WORK, RESULTS, frozen, save

PROMPT = ('Answer the question using the supplied slide images. Each image is preceded by its ORIGINAL_PAGE_ID marker. '
          'For evidence_pages, use those marker IDs, not image positions or page numbers printed inside slides. '
          'The supplied original page IDs are: {pages}. Return only one JSON object with exactly '
          'two fields: "answer" (a short string, no explanation) and "evidence_pages" '
          '(an array of original 1-based page numbers that support the answer).\nQuestion: ')


def worker(payload_path, config_path, result_path):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs
    from PIL import Image
    cfg = json.loads(Path(config_path).read_text())
    row = json.loads(Path(payload_path).read_text())
    assert set(row) == {'qa_id', 'deck_name', 'question', 'images', 'selected_pages'}, 'Unexpected inference fields'
    folder = Path(result_path).parent
    images = []
    preprocess_started = time.perf_counter()
    for page, source in enumerate(row['images'], 1):
        with Image.open(source) as im:
            im = im.convert('RGB')
            im.thumbnail((cfg['image_max_edge'], cfg['image_max_edge']), Image.Resampling.LANCZOS)
            target = folder/f'page-{page:02d}.png'
            im.save(target)
            images.append(str(target))
    preprocess_seconds = time.perf_counter()-preprocess_started
    started = time.perf_counter()
    model, processor = load(cfg['model']['snapshot_path'])
    load_seconds = time.perf_counter()-started
    prompt = PROMPT.format(pages=', '.join(map(str,row['selected_pages']))) + row['question']
    content=[]
    for page in row['selected_pages']:
        content.extend([{'type':'text','text':f'\nORIGINAL_PAGE_ID={page}\n'}, {'type':'image'}])
    content.append({'type':'text','text':prompt})
    message={'role':'user','content':content}
    formatted = apply_chat_template(processor, model.config, message, num_images=len(images))
    save(folder/'message.json',message)
    assert formatted.count('<|image_pad|>')==len(images)
    cursor=0
    for page in row['selected_pages']:
        label_at=formatted.index(f'ORIGINAL_PAGE_ID={page}\n',cursor)
        image_at=formatted.index('<|image_pad|>',label_at)
        cursor=image_at+len('<|image_pad|>')
    (folder/'prompt.txt').write_text(formatted)
    inputs = prepare_inputs(processor, images=images, prompts=formatted, image_token_index=model.config.image_token_index)
    grids = inputs['image_grid_thw'].tolist()
    assert len(grids) == len(images), 'Image input silently lost'
    tokens = int(inputs['input_ids'].shape[-1])
    visual_tokens = int((inputs['input_ids']==model.config.image_token_index).sum().item())
    usage = {'input_tokens': tokens, 'visual_tokens': visual_tokens, 'nonvisual_input_tokens': tokens-visual_tokens,
        'image_grid_thw': grids, 'preprocess_seconds': preprocess_seconds, 'model_load_seconds': load_seconds}
    del inputs
    mx.clear_cache()
    mx.reset_peak_memory()
    base = {'qa_id': row['qa_id'], 'deck_id': row['deck_name'], 'condition': cfg['condition'],
        'selected_pages': row['selected_pages'], 'answer_raw': '', 'answer_parsed': '',
        'predicted_evidence_pages': [], 'evidence_pages': [], **usage}
    if tokens+cfg['max_tokens'] > cfg['total_token_limit']:
        save(Path(result_path), {**base, 'status': 'resource_limit', 'error': 'Total prompt plus output allowance exceeds fixed limit; no truncation'})
        return
    started = time.perf_counter()
    output = generate(model, processor, formatted, images, max_tokens=cfg['max_tokens'], temperature=0., verbose=False)
    raw = output.text
    result = {**base, 'answer_raw': raw, 'answer_generation_seconds': time.perf_counter()-started,
        'mlx_peak_memory_bytes': mx.get_peak_memory(), 'generation_tokens': getattr(output,'generation_tokens',None),
        'reported_prompt_tokens': getattr(output,'prompt_tokens',None), 'model_calls': 1}
    if result['reported_prompt_tokens'] != tokens:
        save(Path(result_path), {**result, 'status': 'inference_error', 'error': 'Prompt token count changed between preparation and generation'})
        return
    try:
        parsed = json.loads(raw.strip())
        assert isinstance(parsed,dict) and set(parsed)=={'answer','evidence_pages'}
        assert isinstance(parsed['answer'],str)
        ev = parsed['evidence_pages']
        assert isinstance(ev,list) and len(set(ev))==len(ev) and all(type(p) is int and 1<=p<=20 for p in ev)
        result.update(status='ok', answer_parsed=parsed['answer'], predicted_evidence_pages=ev, evidence_pages=sorted(ev),
            predicted_evidence_outside_input=sorted(set(ev)-set(row['selected_pages'])))
    except (ValueError,TypeError,AssertionError) as e:
        result.update(status='parse_error', error=f'{type(e).__name__}: {e}')
    save(Path(result_path), result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', nargs=3)
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    parser.add_argument('--run-name',default='pilot40_full20_labeled_edge768_v2')
    parser.add_argument('--selection-count',type=int)
    parser.add_argument('--image-max-edge',type=int,default=768)
    parser.add_argument('--max-items',type=int)
    parser.add_argument('--condition',choices=['Full20','RetrieveK'],default='Full20')
    parser.add_argument('--retrieval-file',type=Path)
    parser.add_argument('--k',type=int,default=4)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if args.split=='test':
        raise RuntimeError('Test execution requires a separately locked real-development protocol; not enabled by pilot runner yet')
    payloads=json.loads((RESULTS/'pilot_payloads.json').read_text())
    if args.selection_count is not None:
        assert 1<=args.selection_count<=len(payloads)
        payloads=payloads[:args.selection_count]
    retrieval = json.loads(args.retrieval_file.read_text()) if args.retrieval_file else None
    if args.condition=='RetrieveK' and retrieval is None:
        raise ValueError('RetrieveK requires a frozen retrieval file')
    run=RESULTS/args.run_name
    run.mkdir(parents=True,exist_ok=True)
    cfg={'scope':'Fixed dev page-binding check; first pre-fixed pilot IDs; not official test score','split':args.split,'condition':args.condition,
        'selection_count':args.selection_count,'page_binding':'Explicit ORIGINAL_PAGE_ID text immediately before each image',
        'parser':'Strict JSON; evidence pages must be distinct integers 1..20; unseen-page claims recorded separately, not repaired or converted into QA parse failures',
        'image_max_edge':args.image_max_edge,'image_resize':'Pillow thumbnail LANCZOS, preserve aspect ratio, no upscaling',
        'temperature':0.,'max_tokens':256,'total_token_limit':16384,'timeout_seconds':180,'retries':0,
        'model':json.loads((WORK.parent/'pptbench_reproduction/results/model_snapshot.json').read_text()),
        'dataset_revision':json.loads((RESULTS/'hf_dataset_manifest.json').read_text())['revision'],
        'qa_ids':[r['qa_id'] for r in payloads], 'prompt':PROMPT,
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions':{name:importlib.metadata.version(name) for name in ('mlx','mlx-vlm','transformers','Pillow','numpy')},
        'image_audit_sha256':hashlib.sha256((RESULTS/f'image_audit_{args.split}.json').read_bytes()).hexdigest(),
        'retrieval_sha256':hashlib.sha256(args.retrieval_file.read_bytes()).hexdigest() if args.retrieval_file else None,
        'k':args.k if args.condition=='RetrieveK' else 20,
        'isolation':'one fresh process/model per question; load overhead included in end-to-end latency'}
    frozen(run/'manifest.json',cfg)
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    for row in payloads:
        paths=[WORK/'images'/args.split/row['deck_name']/f'{p:02d}.jpg' for p in range(1,21)]
        assert all(p.exists() for p in paths), f'Missing images for {row["qa_id"]}; export all pilot decks first'
    lock=run/'.running.lock'
    fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        processed=0
        for row in payloads:
            folder=run/'items'/str(row['qa_id']);folder.mkdir(parents=True,exist_ok=True)
            target=folder/'result.json'
            if target.exists():
                assert json.loads(target.read_text())['config_hash']==cfg_hash
                continue
            if args.max_items is not None and processed>=args.max_items:
                break
            payload={k:row[k] for k in ('qa_id','deck_name','question')}
            selected = list(range(1,21)) if args.condition=='Full20' else sorted(retrieval['items'][str(row['qa_id'])]['ranking'][:args.k])
            assert len(selected)==cfg['k'] and len(set(selected))==len(selected)
            payload['selected_pages']=selected
            payload['images']=[str(WORK/'images'/args.split/row['deck_name']/f'{p:02d}.jpg') for p in selected]
            save(folder/'payload.json',payload)
            started=time.perf_counter()
            with (folder/'worker.log').open('w') as log:
                try:
                    p=subprocess.run([sys.executable,__file__,'--worker',str(folder/'payload.json'),str(run/'manifest.json'),str(target)],stdout=log,stderr=log,timeout=cfg['timeout_seconds'])
                    status='backend_error' if p.returncode else 'missing_result'
                except subprocess.TimeoutExpired:
                    status='timeout'
            result=json.loads(target.read_text()) if target.exists() else {'qa_id':row['qa_id'],'deck_id':row['deck_name'],
                'condition':args.condition,'selected_pages':selected,'status':status,'answer_raw':'','answer_parsed':'','evidence_pages':[],'predicted_evidence_pages':[]}
            result.update(config_hash=cfg_hash,run_id=args.run_name,end_to_end_seconds=time.perf_counter()-started)
            save(target,result)
            processed+=1
            all_results=[json.loads(p.read_text()) for p in (run/'items').glob('*/result.json')]
            from collections import Counter
            save(run/'progress.json',{'target_count':len(payloads),'completed':len(all_results),'status_counts':dict(Counter(r['status'] for r in all_results)),'complete':len(all_results)==len(payloads)})
            print(json.dumps({'qa_id':row['qa_id'],'status':result['status'],'completed':len(all_results),'target':len(payloads),'seconds':result['end_to_end_seconds']}),flush=True)
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
