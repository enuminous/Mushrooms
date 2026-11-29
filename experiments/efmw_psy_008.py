import numpy as np
import csv
from pathlib import Path
# Historical calibration: 128 samples; independent test: one binary-state observation.
# Correlation is computed after subtracting the observable historical reference.
N=300; T=128; K=9; threshold=.65
rows=[]
for seed in range(8):
 for env in ['independent','exact','noisy','delayed','shared']:
  rng=np.random.default_rng(seed)
  truth=rng.normal(size=(N,T,1)); err=rng.normal(size=(N,T,K)); z=err.copy()
  if env in ['exact','noisy','delayed']:
   for j in range(1,5):
    base=err[:,:,0] if env!='delayed' else np.roll(err[:,:,0],j%2+1,axis=1)
    z[:,:,j]=base if env!='noisy' else .85*base+np.sqrt(1-.85**2)*err[:,:,j]
  if env=='shared': z[:,:,:5]=.85*err[:,:,0,None]+np.sqrt(1-.85**2)*err[:,:,:5]
  obs=truth+z; residual=obs-truth
  def corr(a,b):
   a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
   return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
  graphs={m:np.tile(np.eye(K,dtype=bool),(N,1,1)) for m in ['zero_lag','lag_aware','oracle_copy']}
  for i in range(K):
   for j in range(i+1,K):
    c=corr(residual[:,:,i],residual[:,:,j]); best=c.copy()
    for lag in [1,2]:
     best=np.maximum(best,corr(residual[:,lag:,i],residual[:,:-lag,j])); best=np.maximum(best,corr(residual[:,:-lag,i],residual[:,lag:,j]))
    for m,v in [('zero_lag',c>threshold),('lag_aware',best>threshold),('oracle_copy',np.full(N,env in ['exact','noisy','delayed'] and j<5))]: graphs[m][:,i,j]=graphs[m][:,j,i]=v
  y=rng.choice([-1,1],N); e=rng.normal(size=(N,K))
  if env in ['exact','noisy','delayed','shared']:
   # Delayed streams carry stale noise: fresh independent root for each lag.
   for j in range(1,5):
    base=e[:,0] if env!='delayed' else e[:,1+j%2].copy()
    e[:,j]=base if env in ['exact','delayed'] else .85*base+np.sqrt(1-.85**2)*e[:,j]
  test=y[:,None]*.65+e
  for m,g in [('ordinary',np.tile(np.eye(K,dtype=bool),(N,1,1))),*graphs.items()]:
   # Connected components, equal total weight per inferred cluster.
   for k in range(K): g |= g[:,:,k,None]&g[:,None,k,:]
   weights=1/g.sum(2); score=(weights*test).sum(1)/weights.sum(1)
   pred=np.sign(score); correct=(pred==y); gate=np.abs(score)>=.25
   pairs=np.triu_indices(K,1); actual=graphs['oracle_copy'][:,pairs[0],pairs[1]]
   inferred=g[:,pairs[0],pairs[1]]
   rows.append(dict(seed=seed,environment=env,method=m,n=N,accuracy=correct.mean(),gated_correct=(correct&gate).mean(),gated_wrong=(~correct&gate).mean(),abstain=(~gate).mean(),pair_fp=(inferred&~actual).sum(),pair_fn=(~inferred&actual).sum(),pair_tp=(inferred&actual).sum()))
p=Path(__file__).with_name('efmw_psy_008_results.csv')
with p.open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
