import numpy as np
import csv
from pathlib import Path
rows=[]
for seed in range(8):
 r=np.random.default_rng(seed)
 for decay in [0,.35,.8]:
  for rho in [0,.5]:
   for n in [10,20,40,80,160]:
    p=.15*np.exp(-decay*(n/10-1))
    truth=r.random((5000,n))<p
    prob=np.where(truth,.7,.05)
    first=r.random(truth.shape)<prob
    second=np.where(r.random(truth.shape)<rho,first,r.random(truth.shape)<prob)
    # 160 total tests, first-stage screening capped at 80 to reserve replication
    for budget in [40,160]:
     screened=min(n,budget//2)
     accepted=first[:,:screened]&second[:,:screened]
     t=truth[:,:screened]
     good=(accepted&t).sum(axis=1); bad=(accepted&~t).sum(axis=1)
     # illustrative retention, not measured learning
     retained=r.binomial(good,.8); false_retained=r.binomial(bad,.8)
     rows.append([seed,decay,rho,n,budget,p,good.mean(),bad.mean(),retained.mean(),false_retained.mean(),screened+first[:,:screened].sum(axis=1).mean()])
with open(Path(__file__).with_name('efmw_psy_011_results.csv'),'w') as f:
 w=csv.writer(f);w.writerow(['seed','decay','rho','n','budget','p','true','false','retained_true','retained_false','tests']);w.writerows(rows)
