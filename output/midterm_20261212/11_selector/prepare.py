from pathlib import Path
import json,hashlib,os
D=Path('../../../research/slidevqa_experiments/results/evidence_deletion_v1')
R=Path(os.environ.get('SELECTOR_REVIEW_JSON', 'review.json'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
if __name__=='__main__':
 assert not Path('freeze.json').exists()
 files=[R,D.parent/'human_review.json',D/'dev/labels.json']+[D/s/f for s in ('dev','test') for f in ('tasks.json','per_question.json')]
 Path('inputs.json').write_text(json.dumps({str(f):sha(f) for f in files},indent=2))
 out=[]
 for s in ['dev','test']:
  t=read(D/s/'tasks.json')
  idx=[(x['split'],str(x['qa_id']),x['payload']['selected_pages']) for x in t if x['condition']=='EvidenceComplete'] if s=='dev' else [(x['split'],str(x['qa_id']),x['pages']) for x in read(R)['rows'][:13]]
  for split,i,p in idx:
   z=[x['payload'] for x in t if x['split']==split==s and str(x['qa_id'])==i and x['condition']==('EvidenceComplete' if s=='dev' else 'EvidenceDeleteOne')]
   assert len(z)==(1 if s=='dev' else 2)
   a={k:v for x in z for k,v in zip(x['selected_pages'],x['images'])}
   assert set(a)==set(p) and len(a)==2 and len({(x['question'],x['deck_name']) for x in z})==1
   out.append(dict(split=s,qa_id=i,selected_pages=p,images=[a[k] for k in p],question=z[0]['question'],deck_name=z[0]['deck_name']))
 assert len(set((x['split'],x['qa_id']) for x in out))==len(out)==33
 Path('payload.json').write_text(json.dumps(out,indent=2))
 Path('images.json').write_text(json.dumps({v:sha(v) for x in out for v in x['images']},indent=2))
