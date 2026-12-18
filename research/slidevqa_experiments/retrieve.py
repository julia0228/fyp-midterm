"""Local Apple Vision OCR plus label-free per-deck BM25 ranking."""
import argparse
from collections import Counter
import hashlib
import json
import math
import re
import subprocess
import time
from prepare import WORK, RESULTS, frozen, save


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def rank(question, documents):
    counts = [Counter(tokens(text)) for text in documents]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths)/len(lengths) or 1
    query = sorted(set(tokens(question)))
    scores = []
    for count, length in zip(counts, lengths):
        score = 0.
        for term in query:
            df = sum(term in c for c in counts)
            idf = math.log(1+(len(counts)-df+.5)/(df+.5))
            frequency = count[term]
            score += idf * frequency * 2.5/(frequency+1.5*(.25+.75*length/average))
        scores.append(score)
    return sorted(range(1,21), key=lambda page:(-scores[page-1],page)), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    parser.add_argument('--payloads',type=str,default='pilot_payloads.json')
    parser.add_argument('--output',type=str)
    args = parser.parse_args()
    payload_path = RESULTS/args.payloads
    payloads = json.loads(payload_path.read_text())
    cache = WORK/'ocr'/'apple_vision_rev3'/args.split
    settings = {'engine':'Apple Vision VNRecognizeTextRequest','revision':3,'recognition_level':'accurate',
        'recognition_languages':['en-US'],'language_correction':False,
        'os':subprocess.check_output(['sw_vers','-productVersion'],text=True).strip(),
        'os_build':subprocess.check_output(['sw_vers','-buildVersion'],text=True).strip(),
        'source_sha256':hashlib.sha256((WORK/'vision_ocr.swift').read_bytes()).hexdigest(),
        'binary_sha256':hashlib.sha256((WORK/'bin/vision_ocr').read_bytes()).hexdigest()}
    frozen(cache/'manifest.json',settings)
    for deck in sorted({r['deck_name'] for r in payloads}):
        folder=cache/deck;folder.mkdir(parents=True,exist_ok=True)
        pending=[]
        for page in range(1,21):
            image=WORK/'images'/args.split/deck/f'{page:02d}.jpg'
            assert image.exists(), f'Missing image: {image}'
            output=folder/f'{page:02d}.json'
            sha=hashlib.sha256(image.read_bytes()).hexdigest()
            if output.exists():
                record=json.loads(output.read_text())
                assert record['image_sha256']==sha, 'Cached OCR image mismatch'
            else:
                pending.append((page,image,sha,output))
        if pending:
            started=time.perf_counter()
            result=subprocess.run([str(WORK/'bin/vision_ocr'),*[str(x[1]) for x in pending]],capture_output=True,text=True,timeout=180,check=True)
            rows=[json.loads(line) for line in result.stdout.splitlines()]
            assert len(rows)==len(pending)
            for (page,image,sha,output),record in zip(pending,rows):
                assert Path(record['path'])==image
                assert record['status']=='ok', record
                save(output,{**record,'page':page,'deck_id':deck,'image_sha256':sha})
            save(folder/'cost.json',{'ocr_process_seconds':time.perf_counter()-started,'page_ocr_seconds':sum(r['seconds'] for r in rows),'pages_processed':len(rows)})
        print(json.dumps({'event':'ocr_ready','deck_id':deck}),flush=True)
    items={}
    retrieval_costs={}
    for row in payloads:
        docs=[json.loads((cache/row['deck_name']/f'{p:02d}.json').read_text())['text'] for p in range(1,21)]
        started=time.perf_counter()
        ranking,scores=rank(row['question'],docs)
        retrieval_costs[str(row['qa_id'])]=time.perf_counter()-started
        items[str(row['qa_id'])]={'qa_id':row['qa_id'],'deck_id':row['deck_name'],'ranking':ranking,
            'scores_by_page':scores}
    output=RESULTS/args.output if args.output else RESULTS/f'retrieval_{args.split}_{payload_path.stem}.json'
    frozen(output,{'settings':{'bm25_k1':1.5,'bm25_b':.75,'idf':'log(1+(N-df+.5)/(df+.5))','query':'sorted unique lowercase ASCII alphanumeric tokens; no stopwords or stemming',
        'tie_break':'ascending original page','candidate_pages':20,'ocr':settings,
        'payload_sha256':hashlib.sha256(payload_path.read_bytes()).hexdigest(),
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'items':items})
    save(output.with_name(output.stem+'_cost.json'),retrieval_costs)
    print(json.dumps({'event':'retrieval_ready','path':str(output),'qa_count':len(items)}),flush=True)


if __name__=='__main__':
    from pathlib import Path
    main()
