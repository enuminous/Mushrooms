import numpy as np
import csv
N=20000; T=80
rows=[]
for decay in [0,.03,.10]:
 for mode in ['alternating','blocked','periodic','adaptive']:
  totals=[]
  for seed in range(8):
   r=np.random.default_rng(seed); truth=r.random((T,N))<.15; u=r.random((T,N)); v=r.random((T,N)); retain=r.random((T,N)); q=np.zeros((40,N),bool); born=np.zeros((40,N),int); head=tail=0; good=np.zeros(N); bad=good.copy(); kept=good.copy()
   for t in range(T):
    gen= (t%2==0 if mode=='alternating' else t<40 if mode=='blocked' else t%10<5 if mode=='periodic' else (tail-head<4 and tail<40))
    if gen:
     q[tail]=truth[t]; born[tail]=t; tail+=1
    elif head<tail:
     z=q[head]; age=t-born[head]; passed=(u[t]<np.where(z,.7,.05)) & (v[t]<np.where(z,.7,.05)); good+=passed&z; bad+=passed&~z; kept+=passed&z&(retain[t]<.8*np.exp(-decay*age)); head+=1
   assert head==tail==40,(mode,head,tail)
   totals.append([good.mean(),bad.mean(),kept.mean()])
  rows.append([decay,mode,*np.mean(totals,axis=0)])
with open('/mnt/data/efmw_psy_012_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['decay','schedule','true','false','retained_true']);w.writerows(rows)
print(*rows,sep='\n')
