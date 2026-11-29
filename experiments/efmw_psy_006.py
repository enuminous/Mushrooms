import numpy as np, csv
from pathlib import Path
N=10000; T=12
rows=[]
for seed in range(8):
 for env in ['independent','single_adversary','common_failure','common_failure_flagged','missing']:
  rng=np.random.default_rng(seed); truth=rng.choice([-1,1],N); u=rng.random((N,T,3)); y=truth[:,None,None]*np.where(u<.8,1,-1); avail=np.ones_like(y,dtype=bool)
  if env=='single_adversary': y[:,:,0]*=-1
  if 'common_failure' in env:
   bad=rng.random(N)<.3; y[bad]*=-1
  if env=='missing': avail=rng.random(y.shape)<.2
  flag=np.zeros(N,dtype=bool)
  if env=='common_failure_flagged': flag=rng.random(N)<np.where(bad,.85,.1)
  z=y*avail; s=z.sum((1,2)); single=z[:,:,0].sum(1); votes=np.sign(z.sum(1)).sum(1)
  # identical pooled accumulation for last three arms; flag is external, imperfect provenance evidence
  for arm,score,gate in [('single',single,np.ones(N,bool)),('majority',votes,np.ones(N,bool)),('pooled',s,np.ones(N,bool)),('abstain',s,np.abs(s)>=8),('provenance_gate',s,(np.abs(s)>=8)&~flag)]:
   d=np.where(gate,np.sign(score),0); correct=np.mean(d==truth); wrong=np.mean(d==-truth); abstain=np.mean(d==0)
   rows.append([seed,env,arm,correct,wrong,abstain,wrong+.2*abstain])
with open(Path(__file__).with_name('efmw_psy_006_results.csv'),'w') as f:
 w=csv.writer(f); w.writerow(['seed','environment','arm','correct','wrong','abstain','loss']); w.writerows(rows)
for env in dict.fromkeys(r[1] for r in rows):
 print(env)
 for arm in dict.fromkeys(r[2] for r in rows):
  print(arm,np.round(np.mean([r[3:] for r in rows if r[1]==env and r[2]==arm],axis=0)*100,2))
