import numpy as np, csv
from pathlib import Path
N=2000
ARMS=['instant','fixed5','fixed20','fixed80','adaptive']
REGIMES=['clean','sparse','flagged_corruption','hidden_corruption','false_flag']
def run(seed,target,regime):
 r=np.random.default_rng(seed); x=np.full((5,N),-1.); m=np.zeros_like(x); noise=np.zeros(N); budget=np.zeros_like(x)
 for t in range(600):
  active=100<=t<300
  noise=.85*noise+np.sqrt(1-.85**2)*r.normal(size=N)
  z=r.normal(size=N); obs=r.random(N)<(.25 if regime=='sparse' else .8)
  burst=220<=t<300
  corrupt=burst and regime in ['flagged_corruption','hidden_corruption']
  flag=burst and regime in ['flagged_corruption','false_flag']
  e=(-1 if corrupt else 1)*target+1.5*noise
  if active:
   tau=np.array([1,5,20,80,80 if flag else 5])[:,None]
   m=np.where(obs,m+(e-m)/tau,m)
   # Identical absolute correction impulse at every observed step; no correction in gaps.
   c=.9*obs*np.sign(m-x); budget+=np.abs(c)*.01
  else: c=0
  drift=-2*x*(x*x-1)*(3*x*x-1)
  x+=.01*(drift+c)+(.75 if active else .08)*.1*z
  if t==299: end=(x*target>.5).mean(axis=1)
 assert np.max(np.ptp(budget,axis=0))<1e-10
 return end,(x*target>.5).mean(axis=1),budget.mean(axis=1)
if __name__=='__main__':
 rows=[]
 for regime in REGIMES:
  for target in [1,-1]:
   for seed in [501,502,503,504,505,506,507,508]:
    a,b,c=run(seed,target,regime)
    for i,arm in enumerate(ARMS): rows.append([regime,target,seed,arm,a[i],b[i],c[i]])
 with open(Path(__file__).with_name('efmw_psy_003_results.csv'),'w') as f:
  w=csv.writer(f);w.writerow(['regime','target','seed','arm','end','recovery','budget']);w.writerows(rows)
