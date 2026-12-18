from ocr import *
from collections import defaultdict
from random import Random
from statistics import mean
import csv
methods=['Top4','Neighbor','Complement']
lock=read(O/'lock.json')
assert all(sha(O/k)==v for k,v in lock['hashes'].items())
assert sha(D)==read(O/'inputs.json')[str(D.relative_to(S))]
labels={str(x['qa_id']):x for x in map(json.loads,D.read_text().splitlines())}
rows=[];empty=[]
def write(name,data):
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
for x in read(O/'selected.json'):
 l=labels[x['id']];assert x['deck']==l['deck_name']
 e=set(l.get('evidence_pages') or [])
 if not e:empty.append(x['id']);continue
 assert e<=set(range(1,21))
 x['evidence']=sorted(e);x['group']='multi' if len(e)>1 else 'single'
 for m in methods:
  a=set(x[m]);assert len(a)==4 and sorted(a)==x[m+'_sorted']
  x[m+'_covered']=int(e<=a);x[m+'_recall']=len(a&e)/len(e)
 rows.append(x)
assert len(set(x['id'] for x in rows)) + len(empty)+len(lock['excluded'])==len(labels)==1652
write('questions.csv',rows)
put(O/'empty_labels.json',empty)
def pct(a,p):
 b=sorted(a);i=p*(len(b)-1);k=int(i)
 return b[k]+(i-k)*(b[k+1]-b[k])
out=[]
for g in ['multi','single','all']:
 sub=[x for x in rows if g=='all' or x['group']==g];n=len(sub)
 decks=defaultdict(list)
 for x in sub:decks[x['deck']].append(x)
 for m in methods:
  def delta(x,k):return x[m+'_'+k]-x['Top4_'+k]
  gain,loss,both,none=[sum((x[m+'_covered'],x['Top4_covered'])==pair for x in sub) for pair in [(1,0),(0,1),(1,1),(0,0)]]
  assert gain+loss+both+none==n and gain-loss==sum(delta(x,'covered') for x in sub)
  z=dict(group=g,method=m,n=n,decks=len(decks),gain=gain,loss=loss,both=both,neither=none,same_set=sum(x[m+'_sorted']==x['Top4_sorted'] for x in sub),ms=mean(x[m+'_ms'] for x in sub))
  for k in ['covered','recall']:
   z[k]=100*mean(x[m+'_'+k] for x in sub)
   z[k+'_pp']=100*mean(delta(x,k) for x in sub)
   pairs=[(len(decks[d]),sum(delta(x,k) for x in decks[d])) for d in sorted(decks)]
   rng=Random(20261213);vals=[]
   if m!='Top4':
    for i in range(2000):
     weights,diffs=zip(*rng.choices(pairs,k=len(pairs)))
     vals.append(100*sum(diffs)/sum(weights))
   for label,p in [('lo',.025),('hi',.975)]:z[k+'_'+label]=pct(vals,p) if vals else 0
  out.append(z)
  print(g,m,n,z['covered'],z['covered_pp'],gain,loss)
write('summary.csv',out)
