"""Deck-cluster paired bootstrap over complete, explicitly aligned predictions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from score import read, keyed, score
from prepare import RESULTS, save

parser=argparse.ArgumentParser()
parser.add_argument('--labels',required=True)
parser.add_argument('--a',required=True,help='Reference run directory')
parser.add_argument('--b',required=True,help='Comparison run directory; differences are B minus A')
parser.add_argument('--output',required=True)
parser.add_argument('--seed',type=int,default=20261202)
parser.add_argument('--replicates',type=int,default=2000)
args=parser.parse_args()
labels=read(args.labels)
a=keyed(read(Path(args.a)/'predictions.json'))
b=keyed(read(Path(args.b)/'predictions.json'))
truth=keyed(labels)
assert set(a)==set(b)==set(truth), 'Only complete identical sample scopes can be paired'
metrics=[(task,metric) for task in ('QA','Evidence','Main') for metric in ('F1','EM')]
decks=defaultdict(list)
for row in labels:
    key=str(row['qa_id'])
    first=score([row],[a[key]])
    second=score([row],[b[key]])
    delta=[second[task][metric]-first[task][metric] for task,metric in metrics]
    decks[row['deck_name']].append(delta)
names=sorted(decks)
counts=np.array([len(decks[name]) for name in names])
sums=np.array([np.array(decks[name]).sum(axis=0) for name in names])
rng=np.random.default_rng(args.seed)
indices=rng.integers(0,len(names),size=(args.replicates,len(names)))
samples=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)[:,None]
estimate=sums.sum(axis=0)/counts.sum()
interval=np.quantile(samples,[.025,.975],axis=0)
result={'scope':'Paired deck-cluster bootstrap; B minus A; failure predictions remain in denominator',
    'qa_count':len(labels),'deck_count':len(names),'seed':args.seed,'replicates':args.replicates,
    'a':args.a,'b':args.b,'differences':{f'{task}_{metric}':{'estimate':float(estimate[i]),'ci95':[float(interval[0,i]),float(interval[1,i])]} for i,(task,metric) in enumerate(metrics)}}
save(Path(args.output),result)
print(json.dumps(result))
