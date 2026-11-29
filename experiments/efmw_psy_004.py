import numpy as np, csv
N=2000; T=120
rows=[]
for seed in range(8):
 r=np.random.default_rng(seed); noise=r.normal(0,.65,(T,N,3)); process=r.normal(0,1,(T,N))
 for env in ['stable','genuine_change','single_corrupt','coordinated_corrupt']:
  truth=np.ones(T); signal=np.ones((T,3))
  if env=='genuine_change': truth[40:]=-1; signal[40:]=-1
  if env=='single_corrupt': signal[40:80,0]=-1
  if env=='coordinated_corrupt': signal[40:]=-1
  obs=signal[:,None,:]+noise
  for arm in ['mean_fixed','median_fixed','adaptive_mean','adaptive_median']:
   x=np.ones(N); m=np.ones(N); total=np.zeros(N); correct=0; brier=0
   for t in range(T):
    y=obs[t]; e=np.median(y,axis=1) if 'median' in arm else y.mean(axis=1)
    disagreement=y.std(axis=1)
    tau=np.where(disagreement>.85,30.,5.) if 'adaptive' in arm else 10.
    m+=(e-m)/tau
    # Identical correction magnitude, differing direction; no truth input.
    u=.045*np.sign(m); total+=abs(u)
    sigma=.16 if 30<=t<85 else .035
    x+=.025*(x-x**3)+u+sigma*process[t]; x=np.clip(x,-1.8,1.8)
    if t>=85:
     correct+=np.mean(np.sign(x)==truth[t]); p=1/(1+np.exp(-3*x)); brier+=np.mean((p-(truth[t]>0))**2)
   rows.append([seed,env,arm,100*np.mean(np.sign(x)==truth[-1]),100*correct/35,brier/35,total.mean()])
with open('/mnt/data/efmw_psy_004_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed','environment','arm','final_accuracy_pct','recovery_accuracy_pct','brier','correction_budget']);w.writerows(rows)
for env in ['stable','genuine_change','single_corrupt','coordinated_corrupt']:
 for arm in ['mean_fixed','median_fixed','adaptive_mean','adaptive_median']:
  a=np.array([v[3:] for v in rows if v[1:3]==[env,arm]]);print(env,arm,np.round(a.mean(0),4))
