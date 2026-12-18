"""Read only frozen development inputs. Run with -B."""
import sys,csv,json,hashlib
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent
D=O.parent/'05_retrieval_dev'
S=O.parents[2]/'research/slidevqa_experiments'
sys.path.insert(0,str(D))
def read(p):return json.loads(p.read_text())
def check(p,h):assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
for k,h in read(D/'lock.json')['hashes'].items():check(D/k,h)
check(S/'retrieve.py',read(D/'inputs.json')['retrieve.py'])
from choose import rank,tokens,pick
meta=read(D/'pages.json')
questions={str(x['qa_id']):x['question'] for x in read(D/'questions.json')}
stop=set('a an the and or if in on at by to of for from with as is are was were be been do does did has have had how what which who when where why that this these those it its their there can would could will s than between both many much according about'.split())
def join(a):return ' '.join(map(str,sorted(a)))
def save(name,data):
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
rows=[];pages=[];flips=[];cache={}
def img(d,p):return S/'images/dev'/d/f'{p:02}.jpg'
for x in csv.DictReader((D/'questions.csv').open()):
 if x['group']!='multi':continue
 d=x['deck'];i=x['id'];q=questions[i];e=set(json.loads(x['evidence']))
 if d not in cache:
  docs=[]
  for p in range(1,21):
   k=f'{d}/{p:02}.json';h,g,_,old=meta[k]
   f=(S/'ocr/apple_vision_rev3/dev' if old else D/'cache')/k
   check(f,g);docs.append(read(f)['text'])
  cache[d]=docs
 docs=cache[d];r,s=rank(q,docs);b=set(r[:4]);Q=set(tokens(q))
 W={p:set(tokens(docs[p-1]))&Q for p in r}
 left=Q-W[r[0]]-W[r[1]]
 avail=left.intersection(*[set.union(*W.values())])
 for m in ['Neighbor','Complement']:
  a=pick(m,r,q,docs);A=set(a)
  assert a==json.loads(x[m]) and r[:4]==json.loads(x['Top4'])
  diff=int(e<=A)-int(e<=b);out=b-A;inc=A-b
  assert diff==int(x[m+'_covered'])-int(x['Top4_covered'])
  novel={a[2]:left&W[a[2]],a[3]:(left-W[a[2]])&W[a[3]]}
  extra=set.union(*(W[p] for p in A))-set.union(*(W[p] for p in b))
  z=dict(id=i,method=m,delta=diff,n=len(e),span=max(e)-min(e),gold=join(e),goldRanks=join(r.index(p)+1 for p in e),worst=max(r.index(p)+1 for p in e),top=int(e<=b),covered=int(e<=A),same=int(b==A),bm25=str(r[:4]),picked=str(a),lost=join(e&out),added=join(e&inc),removedRanks=join(r.index(p)+1 for p in e&out),addedRanks=join(r.index(p)+1 for p in e&inc),available=join(avail),step3=join(novel[a[2]]),step4=join(novel[a[3]]),extra=join(extra),contentExtra=join(extra-stop),deck=d,question=q)
  rows.append(z)
  if diff:flips.append(z)
  for j,p in enumerate(r,1):
   if diff and p in e|A|b:check(img(d,p),meta[f'{d}/{p:02}.json'][0])
   pages.append(dict(id=i,method=m,page=p,rank=j,score=s[p-1],gold=int(p in e),action='in' if p in inc else 'out' if p in out else 'keep' if p in A else '-',delta=diff,overlap=join(W[p]),content=join(W[p]-stop),new=join(novel.get(p,[])),ocr=docs[p-1] if diff and p in e|A|b else ''))
assert len(rows)==430 and len(set(x['id'] for x in rows))==215
save('questions',rows);save('pages',pages);save('changes',flips)
stats=[]
for m,expected in [('Neighbor',(7,42)),('Complement',(5,6))]:
 sub=[x for x in rows if x['method']==m]
 for key,fn in [('all',lambda x:'all'),('span',lambda x:min(6,x['span'])),('worst',lambda x:min(6,x['worst'])),('terms',lambda x:'none available' if not x['available'] else 'no extra' if not x['extra'] else 'content' if x['contentExtra'] else 'stop only')]:
  for v in sorted(set(map(fn,sub))):
   t=[x for x in sub if fn(x)==v]
   vals=[sum(x[k] for x in t) for k in ['top','covered','same']]+[sum(x['delta']==j for x in t) for j in [1,-1]]
   if key=='all':assert tuple(vals[-2:])==expected
   print(m[0],key,v,len(t),*vals)
   stats.append(dict(method=m,group=key,value=v,n=len(t),**dict(zip(['top','covered','same','gain','loss'],vals))))
 for j in [1,-1]:
  t=[x for x in sub if x['delta']==j]
  print(j,Counter(x['addedRanks'] or x['removedRanks'] for x in t),Counter(x['n'] for x in t))
  u=[p for p in pages if p['method']==m and p['delta']==j and p['action']==('in' if j==1 else 'out') and p['gold']]
  print('zero overlap/no content',sum(not p['overlap'] for p in u),sum(not p['content'] for p in u))
save('summary',stats)
flips.sort(key=lambda x:(x['method'],-x['delta']))
index=['# 开发集变动原图索引','自动分析。每行依次为 BM25 前四页及换入页。星号为标注页，减号为换出页，加号为换入页。点击页码查看原始 JPG。']
for k in range(0,len(flips),10):
 sheet=Image.new('RGB',(1080,1500),'#ddd');draw=ImageDraw.Draw(sheet)
 name=f'grid{k//10}.jpg';index+=['',f'![]({name})','']
 for y,z in enumerate(flips[k:k+10]):
  b=json.loads(z['bm25']);a=json.loads(z['picked']);d=z['deck']
  line=f"{z['method']} {z['delta']:+} Q{z['id']}"
  for j,p in enumerate(b+[p for p in a if p not in b]):
   label=('*' if str(p) in z['gold'].split() else '')+('+' if p not in b else '-' if p not in a else '')+str(p)
   f=img(d,p);line+=f' [{label}](../../../{f.relative_to(O.parents[2])})'
   im=Image.open(f);im.thumbnail((178,128));sheet.paste(im,(180*j,y*150+20))
   draw.text((180*j,y*150),f"{z['id']} {label}",fill='black')
  index+=['- '+line]
 sheet.save(O/name,quality=90)
(O/'gallery.md').write_text('\n'.join(index))
for name,items,w,h,cols in [('overview',[(z['id'],int(z['lost'] or z['added'])) for z in flips],152,115,8),('examples',[(i,p) for i,pp in [('549',[15,16]),('732',[4,5]),('1391',[9,13]),('1082',[5,6])] for p in pp],400,300,2)]:
 sheet=Image.new('RGB',(cols*w,((len(items)+cols-1)//cols)*(h+16)),'#ddd')
 draw=ImageDraw.Draw(sheet)
 for j,(i,p) in enumerate(items):
  d=next(z['deck'] for z in flips if z['id']==i)
  im=Image.open(img(d,p));im.thumbnail((w-2,h))
  x=j%cols*w;y=j//cols*(h+16)
  sheet.paste(im,(x,y+16));draw.text((x,y),f'Q{i} p{p}',fill='black')
 sheet.save(O/(name+'.jpg'),quality=94)
