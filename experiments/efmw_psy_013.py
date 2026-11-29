import numpy as np
import csv
from pathlib import Path
# 40 candidates, 40 verification operations, two tests per operation.
# FIFO blocks; common random numbers indexed by candidate, not time.
rows=[]
for seed in range(8):
 r=np.random.default_rng(seed)
 u=r.random((10000,40,4))
 for gain in [0,.12,.24]:
  for decay in [0,.03,.10]:
   for b in [1,2,4,5,8,10,20,40]:
    j=np.arange(40)%b
    p=.08+gain*(1-np.exp(-j/4))
    truth=u[:,:,0]<p
    passed=(u[:,:,1]<np.where(truth,.7,.05)) & (u[:,:,2]<np.where(truth,.7,.05))
    retained=u[:,:,3]<.8*np.exp(-decay*b)
    accepted=passed & retained
    rows.append([seed,gain,decay,b,np.mean(np.sum(truth & accepted,axis=1)),np.mean(np.sum(~truth & accepted,axis=1)),np.mean(np.sum(truth,axis=1))])
p=Path(__file__).with_name('efmw_psy_013_results.csv')
with p.open('w') as f:
 w=csv.writer(f);w.writerow(['seed','gain','decay','block','true_retained','false_retained','true_generated']);w.writerows(rows)
for gain in [0,.12,.24]:
 for decay in [0,.03,.10]:
  a=np.array([x for x in rows if x[1]==gain and x[2]==decay]); print(gain,decay,[(b,round(a[a[:,3]==b,4].mean(),3),round(a[a[:,3]==b,5].mean(),3)) for b in [1,2,4,5,8,10,20,40]])
