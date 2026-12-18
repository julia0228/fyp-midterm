from freeze import *
from collections import Counter
from statistics import mean
def rows(n):return list(csv.DictReader(open(n+'.csv')))
for manifest in [read('freeze.json')['hash'],read('inputs.json'),read('images.json')]:
 for k,v in manifest.items():assert sha(k)==v,k
print('Frozen files, inputs and source images verified')
def index(a,s=None):
 d={(s or x['split'],str(x['qa_id'])):x for x in a}
 assert len(d)==len(a)
 return d
pred=index(sum([read(D/s/'per_question.json') for s in ['dev','test']],[]))
lab=index(read(D/'dev/labels.json'),'dev')
hr=index(read(D.parent/'human_review.json'),'dev')
exp=read(R); rev=index(exp['rows'][:13])
Path('human13.json').write_text(json.dumps(list(rev.values()),ensure_ascii=False,indent=2))
roles=index(rows('roles'));pages=rows('pages')
assert len(pages)==66 and len(lab)==20 and len(rev)==13 and set(roles)==set(lab)|set(rev)
pairs=[];human=[];diff=[];sources=[]
for key,x in index(read('payload.json')).items():
 s,i=key;r=roles[key];q=pred[key];p=x['selected_pages'];a=int(r['answer']);b=int(r['selector'])
 assert q['question']==x['question'] and q['deck']==x['deck_name'] and set(p)==set(q['official_or_human_pages'])==set(q['complete']['input_pages'])=={a,b}
 assert len(q['deleted'])==2
 single={}
 for y in q['deleted']:
  k,=y['input_pages'];assert set(p)=={k,y['removed_page']}
  single[k]=y
 if s=='dev':
  l=lab[key];h=hr[key]
  assert l['roles']==q['roles'] and l['roles_source']==q['roles_source'] and h['page_facts']==l['human_review']['page_facts'] and set(h['evidence_pages'])==set(p)
  if l['roles_source']=='review_fields':assert {v:int(k) for k,v in h['evidence_roles'].items()}==l['roles']
  a,b=l['roles']['Answer'],l['roles']['Selector']
  sources.append(dict(id=i,source=l['roles_source'],answer=a,selector=b,match=a==int(r['answer']),statement=h['user_statement'],confirmation=h.get('page_confirmation',''),resolution=h.get('id_resolution',''),facts=h['page_facts']))
 else:
  t=rev[key];assert t['pages']==p
  z=t['second'];human.append(dict(id=i,A_page=p[0],B_page=p[1],**{'first_'+k:v for k,v in t['first'].items()},**z))
  for name,y in zip(['full','A','B'],[q['complete'],single[p[0]],single[p[1]]]):
   if int(y['qa']['EM'])!=int(z[name+'Semantic']=='是'):
    diff.append(dict(id=i,condition=name,pages=y['input_pages'],gold=q['official_answer'],output=y['answer'],EM=y['qa']['EM'],semantic=z[name+'Semantic'],format=z[name+'Format']))
 pg,=[u for u in pages if (u['split'],u['qa_id'],u['page'])==(s,i,str(a))]
 g='sufficient' if pg['support']=='S' else {'1':'unique','2+':'multiple'}.get(pg['count'],'other') if pg['support']=='M' else 'other'
 d=dict(split=s,id=i,group=g,answer_page=a,selector_page=b,source=q.get('roles_source','agent frozen'),gold=q['official_answer'])
 for name,y in [('ans',single[a]),('sel',single[b]),('full',q['complete'])]:
  for k in ['input_pages','status','answer']:d[name+'_'+k]=y[k]
  for k in ['EM','F1']:
   d[name+k]=y['qa'][k]
   assert y['status']=='ok' or y['qa'][k]==0
  d[name+'Human']=z[('full' if name=='full' else 'AB'[p.index(y['input_pages'][0])])+'Semantic'] if s=='test' else ''
 d['eligible']=d['ans_status']==d['full_status']=='ok'
 d['three_ok']=d['eligible'] and d['sel_status']=='ok'
 d['change']='%d→%d'%(d['ansEM'],d['fullEM']) if d['eligible'] else ''
 d['deltaF1pp']=100*(d['fullF1']-d['ansF1']) if d['eligible'] else ''
 pairs.append(d)
for n,l in [('pairs',pairs),('human',human),('disagreements',diff),('provenance',sources)]:save(n,l)
print(Counter((x['source'],x['match']) for x in sources))
print('Human firstCompleted/completed',exp['firstCompleted'],exp['completed'])
for k in list(human[0])[3:]:print(k,sum(bool(x[k]) for x in human),Counter(x[k] for x in human) if k not in ['first_answer','first_chain','first_notes'] else '')
print('any single semantic',sum('是' in (x['ASemantic'],x['BSemantic']) for x in human))
summ=[];metrics=[]
for s,omit in [('dev',[]),('dev',['7']),('dev',['82']),('dev',['7','82']),('test',[])]:
 scope=s+''.join('-'+i for i in omit)
 allrows=[x for x in pairs if x['split']==s and x['id'] not in omit]
 valid=[x for x in allrows if x['eligible']]
 print(scope,len(allrows),len(valid),sum(x['three_ok'] for x in allrows))
 for label,rs in [('legacy',allrows),('paired',valid),('three',[x for x in allrows if x['three_ok']])]:
  for n in ['ans','full','sel']:
   metrics.append(dict(scope=scope,sample=label,input=n,N=len(rs),hits=sum(x[n+'EM'] for x in rs),EM=100*mean(x[n+'EM'] for x in rs),F1=100*mean(x[n+'F1'] for x in rs)))
 for method in (['EM','Human'] if s=='test' else ['EM']):
  for g in ['all','unique','multiple','sufficient','other']:
   rs=[x for x in valid if g in ('all',x['group'])]
   def hit(x,n):return int(x[n+method] in [1,'是'])
   cells=[[x['id'] for x in rs if (hit(x,'ans'),hit(x,'full'))==c] for c in [(0,1),(1,0),(1,1),(0,0)]]
   net=sum(hit(x,'full')-hit(x,'ans') for x in rs)
   assert sum(map(len,cells))==len(rs) and net==len(cells[0])-len(cells[1])
   w=dict(scope=scope,method=method,group=g,N=len(rs),net=net,official_deltaF1pp=round(mean(x['deltaF1pp'] for x in rs),4) if rs else '')
   for k,c in zip(['gain','loss','keep','miss'],cells):w[k]=len(c);w[k+'_ids']=' '.join(c)
   summ.append(w)
   if rs:print(*w.values())
save('summary',summ);save('metrics',metrics)
assert [x['hits'] for x in metrics[:3]]==[12,9,0]
print('PASS 33 paired records, 66 page observations, 99 condition records, denominators and net identities')
