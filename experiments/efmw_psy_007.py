import numpy as np, csv
N=20000
rows=[]
for seed in range(8):
 r=np.random.default_rng(seed); truth=r.choice([-1,1],N); roots=truth[:,None]*np.where(r.random((N,5))<.8,1,-1)
 for env in ['independent','duplicated','adversarial_root','hidden_dependency','false_merge']:
  z=roots.copy()
  if env=='adversarial_root': z[:,0]=-truth
  ids=np.arange(5) if env=='independent' else np.array([0]*10+[1,2,3,4])
  y=z[:,ids]; reported=ids.copy()
  if env=='hidden_dependency': reported=np.arange(len(ids))
  if env=='false_merge': reported[reported==1]=0
  groups=np.unique(reported); g=np.stack([y[:,reported==i].mean(1) for i in groups],1)
  # Known provenance gives one vote per root; fractional weighting is a sensitivity model.
  weights=np.array([1/np.sqrt(np.sum(reported==i)) for i in reported]); scores={'vote':y.sum(1),'provenance':g.sum(1),'partial_weight':y@weights,'gated':g.sum(1)}
  for arm,s in scores.items():
   d=np.sign(s); d[np.abs(s)<(3 if arm=='gated' else 1e-9)]=0
   c=np.mean(d==truth); w=np.mean(d==-truth); a=np.mean(d==0)
   rows.append([seed,env,arm,c,w,a,w+.2*a])
with open('/mnt/data/efmw_psy_007_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed','environment','arm','correct','wrong','abstain','loss']);w.writerows(rows)
for env in dict.fromkeys(x[1] for x in rows):
 print(env)
 for arm in scores:
  print(arm,np.round(np.mean([x[3:] for x in rows if x[1:3]==[env,arm]],0)*100,2))
