"""Run on the extracted code/data supplement. Python 3 + NumPy/SciPy."""
from collections import Counter,defaultdict
import sys, json, csv
from pathlib import Path
import itertools as it
import numpy as np
from scipy.stats import spearmanr,rankdata,kendalltau
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'data'
def load(folder):
    cells=defaultdict(list)
    for f in sorted((root/folder).glob('*.jsonl')):
        for ln in f.read_text().splitlines():
            r=json.loads(ln)
            cells[r['model'],r['task'],r['layer']].append(r)
    assert all(len(rows)==60 for rows in cells.values())
    return cells
p1,p2=load('phase1/records'),load('phase2')
assert len(p1)==90 and len(p2)==56
def resolution(gs,delta=0):
    n,t=0,0
    for g in gs:
        for x,y in it.combinations(g,2):
            t+=1
            n+=int(abs(x-y)>delta)
    return (n,t,round(n/t,5))
# Published tables transcribed from Canby et al., Table 1 (columns in order,
# skip missing values); Huang et al., RAVEL Table 2 (Entity, Context).
canby=[[.464,.429,.835,.552,.509,.514],[.106,.495,.427,.958,.98,.97],
       [.739,.627,.717,.934,.943,.938],[.841,.597,.920],[.751,.519,.951],[.668,.891,.960]]
ravel=[[40.5,39.5,48.6,48.8,52.2,56.5,53.7,60.1],[39.5,39.1,46.8,50.9,49.8,57.3,53.9,65.6]]
print('Printed scores',resolution(canby),resolution(ravel))
for name,group,key in [('original',p1,'R'),('candidate',p2,'R_cand'),('fixed-max',p2,'R_v1_max'),('fixed-mean',p2,'R_v1_mean')]:
    arr=np.array([[r[key] for r in cell] for cell in group.values()])
    ranks=rankdata(arr.ravel()).reshape(arr.shape)
    print(name, [resolution(arr,x) for x in (0,.001,.01,.05)],'within rank share',ranks.var(axis=1).mean()/ranks.var())
for filt in (False,True):
    g=[rows[0]['per_method'] for (m,t,_),rows in p1.items() if not filt or (t!='gender' and 'gemma' not in m)]
    M=np.array([[row[k]['R'] for k in ['INLP','RLACE','AlterRep','FGSM','PGD']] for row in g])
    first=M.max(axis=1)
    drop=np.delete(M,2,1).max(axis=1)
    print('filtered',filt,'n',len(g),'ceil max, mean, no Alt',sum(first==1),sum(M.mean(1)==1),sum(drop==1),
          'alt strict',sum(first>drop),'first alt',sum(M.argmax(1)==2),'ties',sum((M==first[:,None]).sum(1)>1),'avg drop',np.mean(first-drop))
ae=json.loads((root/'controls/attacker_evaluator.json').read_text())['cells']
for k in ['AlterRep','FGSM','PGD']:
    z=np.array([[v['methods'][k][f'{p}_C_mean'] for p in ('matched','split')] for v in ae.values()])
    print(k,z.mean(axis=0))
models=sorted({k.split('|')[0] for k in ae})
gaps=np.array([[ae[m+'|'+t]['methods']['AlterRep']['gap'] for t in ['sva','sst2']] for m in models])
def two_sided(x):
    return np.mean([abs(np.mean(x*s))>=abs(x.mean())-1e-12 for s in it.product((-1,1),repeat=x.size)])
print('task gaps',gaps.mean(axis=0),'p-cell',two_sided(gaps.ravel()),'p-model',two_sided(gaps.mean(axis=1)))
print('leave model out',[np.delete(gaps,i,0).mean() for i in range(6)])
# One-edit substitution bound, with control, other scores, and examples fixed.
m,s=(np.array([v['methods']['AlterRep'][tag+'_C_pairs'] for v in ae.values()]).ravel()
     for tag in ('matched','split'))
assert len(m)==60 and np.all(m>=s) and np.all(s>=0) and np.all(m<=1)
bound=2*m/(1+m)-2*s/(1+s)
print('AlterRep pairs: higher, tied, mean upper bound',sum(m>s),sum(m==s),bound.mean())
inc=list(csv.DictReader((root/'audit/phase2_inclusion_matrix.csv').open()))
layers={(x['model'],x['task'],int(x['layer'])):int(x['layer_position']) for x in inc}
print('layer counts',Counter(layers[x] for x in p2))
def quality(r):return min(r['eval_acc_zc_oos']+r['eval_acc_ze_oos'])
assert all(len(set(map(quality,cell)))==1 for cell in p2.values())
for cut in (.60,.65,.70,.75,.80):
    rows=[]; counts=Counter()
    for g,cell in p2.items():
        if quality(cell[0])<cut:continue
        counts[g[1]]+=1
        for a in sorted({x['arch'] for x in cell}):
            rows.append([np.median([x[k] for x in cell if x['arch']==a]) for k in ('A','R_cand')])
    print(cut,len(rows)//3,counts,spearmanr(*np.array(rows).T).statistic)
for family in ['linear','nonlinear']:
    rows=[json.loads(l) for l in (root/'reported_code/results/ws5'/('ws5_'+family+'.jsonl')).read_text().splitlines()]
    a,b=np.array([(r['rho_rec'],r['R_cand']) for r in rows if r['control']=='none']).T
    print(family,len(a),kendalltau(a,b).statistic,'spread',np.percentile(b,95)-np.percentile(b,5),'saturated',sum(b[a.argsort()[-len(a)//3:]]>=.98))
