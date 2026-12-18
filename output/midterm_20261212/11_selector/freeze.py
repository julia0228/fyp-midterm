from prepare import *
import csv,datetime
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 if Path('freeze.json').exists():
  assert all(sha(k)==v for k,v in read('freeze.json')['hash'].items())
  quit()
 pages=[];roles=[]
 for x,l,r in zip(read('payload.json'),Path('first.txt').read_text().splitlines(),Path('second.txt').read_text().splitlines(),strict=True):
  base=dict(split=x['split'],qa_id=x['qa_id'])
  for j,t in enumerate([l,r]):
   code,c,m,v,*a=t.split('|')
   pages.append(dict(**base,page=x['selected_pages'][j],target=x['question'],count=code[:-1],support=code[-1],visible_and_exclusions=c,missing=m,salience=v,possible_prior_exposure='paired_page_only' if j else 'none_known',image=x['images'][j]))
  k=int(a[0][0])-1
  roles.append(dict(**base,answer=x['selected_pages'][k],selector=x['selected_pages'][1-k],bridge=a[0][1:]))
 save('pages',pages);save('roles',roles)
 Path('freeze.json').write_text(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),hash={p:sha(p) for p in 'protocol.md inputs.json images.json payload.json first.txt second.txt pages.csv roles.csv prepare.py freeze.py'.split()}),indent=2))
