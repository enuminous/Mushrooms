import numpy as np
import csv
from pathlib import Path
N=10000; T=40; SEEDS=range(8)
rows=[]
for seed in SEEDS:
 for env in ['genuine_change','coordinated_falsehood','verifier_failure','delayed_verification','unavailable_verification']:
  rng=np.random.default_rng(seed)
  truth=np.ones((N,T)); truth[:,10:]= -1 if env=='genuine_change' else 1
  signal=np.ones((N,T)); signal[:,10:]=-1
  y=signal[:,:,None]*np.where(rng.random((N,T,3))<.15,-1,1)
  # Independent channel has 10% error, or 50% in failure condition.
  q=.5 if env=='verifier_failure' else .1
  v=truth*np.where(rng.random((N,T))<q,-1,1)
  avail=rng.random((N,T))<.8
  if env=='delayed_verification': avail[:,10:25]=False
  if env=='unavailable_verification': avail[:,10:]=False
  majority=np.sign(y.sum(axis=2)); m=np.ones(N); logodds=np.zeros(N)
  c=np.zeros((N,T)); d=c.copy(); e=c.copy()
  for t in range(T):
   tau=np.where(np.abs(y[:,t,:].sum(axis=1))==3,5,30)
   m+=(majority[:,t]-m)/tau; c[:,t]=np.where(m>=0,1,-1)
   # Discounted verifier evidence, assuming nominal 90% reliability.
   logodds=.8*logodds+avail[:,t]*v[:,t]*np.log(9)
   d[:,t]=np.where(avail[:,t],v[:,t],majority[:,t])
   e[:,t]=np.where((np.abs(logodds)>=np.log(19)) & avail[:,t],np.sign(logodds),0)
  for name,p in zip('ABCDE',[y[:,:,0],majority,c,d,e]):
   p=p[:,10:]; z=truth[:,10:]; correct=(p==z).mean(); wrong=((p!=z)&(p!=0)).mean(); abstain=(p==0).mean()
   rows.append([seed,env,name,correct,wrong,abstain,correct/(1-abstain) if abstain<1 else float('nan')])
with open(Path(__file__).with_name('efmw_psy_005_results.csv'),'w') as f:
 w=csv.writer(f); w.writerow(['seed','environment','arm','correct','wrong','abstain','conditional_accuracy']); w.writerows(rows)
