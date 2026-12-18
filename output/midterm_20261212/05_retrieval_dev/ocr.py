import json,hashlib,subprocess,time,sys
from pathlib import Path
O=Path(__file__).resolve().parent
S=O.parents[2]/'research/slidevqa_experiments'
D=S/'vendor/SlideVQA-main/annotations/qa/dev.jsonl'
C=S/'ocr/apple_vision_rev3/dev'
B=S/'bin/vision_ocr'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
 p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False) if not isinstance(x,str) else x)
 t.replace(p)
def read(p):return json.loads(p.read_text())
if __name__=='__main__':
 m=read(C/'manifest.json')
 assert m['binary_sha256']==sha(B) and m['source_sha256']==sha(S/'vision_ocr.swift')
 assert m['revision']==3 and m['os_build']==subprocess.check_output(['sw_vers','-buildVersion'],text=True).strip()
 q=[{k:r[k] for k in ('qa_id','deck_name','question')} for r in map(json.loads,D.read_text().splitlines())]
 decks=sorted(set(r['deck_name'] for r in q))
 assert len(q)==len(set(r['qa_id'] for r in q))==1652 and len(decks)==300
 put(O/'questions.json',q)
 config={str(p.relative_to(S)):sha(p) for p in [D,C/'manifest.json',B,S/'retrieve.py',S/'results/retrieval_dev_pilot_payloads.json']}
 if (O/'inputs.json').exists():assert read(O/'inputs.json')==config
 put(O/'inputs.json',config)
 meta={}; errors=[]; start=time.time(); hits=0; new=0
 for i,d in enumerate(decks):
  todo=[]
  for j in range(1,21):
   f=S/'images/dev'/d/f'{j:02}.jpg'; key=f'{d}/{j:02}.json'
   try:
    h=sha(f)
    p=C/key if (C/key).exists() else O/'cache'/key
    if not p.exists():todo.append((j,f,key,h,p));continue
    a=read(p)
    assert (a['status'],a['revision'],a['deck_id'],a['page'],a['image_sha256'])==('ok',3,d,j,h)
    meta[key]=[h,sha(p),a['seconds'],p.is_relative_to(C)];hits+=1
   except Exception as e:errors.append([key,repr(e)])
  if todo:
   try:
    out=subprocess.run([B,*[t[1] for t in todo]],check=True,timeout=180,capture_output=True,text=True)
    rows=list(map(json.loads,out.stdout.splitlines()))
    assert len(rows)==len(todo)
    for (j,f,key,h,p),a in zip(todo,rows):
     assert a['path']==str(f) and a['status']=='ok' and a['revision']==3 and isinstance(a['text'],str)
     put(p,dict(a,page=j,deck_id=d,image_sha256=h))
     meta[key]=[h,sha(p),a['seconds'],False];new+=1
   except Exception as e:
    errors.append([d,repr(e),str(getattr(e,'stderr',''))[:300]])
    if new==0:print(errors[-1],flush=True);break
  status=f'OCR {i+1}/300 decks, {hits} cached, {new} created, {len(errors)} errors, {time.time()-start:.1f}s. Resume: python3 -B {O}/ocr.py'
  put(O/'STATUS.md',status)
  if i%25==0:print(status,flush=True)
 put(O/'errors.json',errors);put(O/'pages.json',meta)
 print(len(meta),errors[:1])
