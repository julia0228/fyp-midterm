from ocr import *
sys.path.insert(0,str(S))
from retrieve import rank,tokens
def pick(method,r,q,docs):
 if method=='Top4':return r[:4]
 a=r[:2]
 if method=='Neighbor':
  for i in [k for j in r[:2] for k in (j-1,j+1)]+r:
   if i in r and i not in a:a.append(i)
   if len(a)==4:break
 else:
  words=[set(tokens(t)) for t in docs]
  left=set(tokens(q))-words[a[0]-1]-words[a[1]-1]
  while len(a)<4:
   i=max((i for i in r if i not in a),key=lambda j:len(left&words[j-1]))
   a.append(i);left-=words[i-1]
 return a
methods=['Top4','Neighbor','Complement']
r=list(range(1,21))
assert pick('Neighbor',r,'',[])==[1,2,3,4]
assert pick('Neighbor',r[::-1],'',[])==[20,19,18,17]
assert pick('Complement',r,'a',['']*20)==r[:4]
assert pick('Complement',r,'a b',['']*3+['a','a','b']+['']*14)==[1,2,4,6]
if __name__=='__main__':
 assert all(sha(S/k)==v for k,v in read(O/'inputs.json').items())
 pilot=read(S/'results/retrieval_dev_pilot_payloads.json')['items']
 pages=read(O/'pages.json');docs={}; done=[];excluded=[];checked=0
 for row in read(O/'questions.json'):
  d=row['deck_name'];q=row['question'];id=str(row['qa_id'])
  if d not in docs:
   docs[d]=[]
   for i in r:
    k=f'{d}/{i:02}.json'
    if k not in pages:break
    p=(C if pages[k][3] else O/'cache')/k
    assert sha(p)==pages[k][1]
    docs[d].append(read(p)['text'])
  if len(docs[d])!=20:excluded.append(id);continue
  t=time.perf_counter(); ranking,_=rank(q,docs[d]);base=time.perf_counter()-t
  if id in pilot:
   assert pilot[id]['ranking']==ranking and pilot[id]['deck_id']==d
   checked+=1
  item=dict(id=id,deck=d)
  for m in methods:
   t=time.perf_counter();a=pick(m,ranking,q,docs[d])
   item[m+'_ms']=1000*(base+time.perf_counter()-t)
   assert len(set(a))==len(a)==4 and set(a)<=set(r)
   item[m]=a;item[m+'_sorted']=sorted(a)
  done.append(item)
 assert checked==len(pilot)
 put(O/'selected.json',done)
 put(O/'lock.json',dict(pilot=checked,excluded=excluded,hashes={n:sha(O/n) for n in ['protocol.md','questions.json','pages.json','inputs.json','choose.py','selected.json']}))
 print('selected',len(done),'pilot matched',checked)
