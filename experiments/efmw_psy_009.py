import numpy as np
import csv
# Observationally identical Gaussian models: direct vs common cause.
# Each trial gets 64 observational pairs plus 32 additional pairs.
N=10000; K=32; r=.8; threshold=.3
rows=[]
for seed in range(8):
 g=np.random.default_rng(seed)
 for world in ['direct','common','failed_direct','spillover_common']:
  direct=world in ('direct','failed_direct')
  x=g.normal(size=(N,K)); e=g.normal(size=(N,K)); y=r*x+np.sqrt(1-r*r)*e
  # Passive observations have identical distributions in both worlds.
  slope=np.mean(x*y,axis=1)/np.mean(x*x,axis=1)
  a=g.choice([-1.,1.],size=(N,K)); noise=g.normal(size=(N,K))
  effective=world in ('direct','spillover_common')
  response=(r*a+np.sqrt(1-r*r)*noise) if effective else noise
  effect=np.mean(a*response,axis=1)
  for method,score in [('passive',slope),('intervention',effect)]:
   pred=np.where(score>threshold,1,np.where(score<.15,0,-1))
   rows.append([seed,world,method,np.mean(pred==int(direct)),np.mean((pred!=-1)&(pred!=int(direct))),np.mean(pred==-1)])
with open('/mnt/data/efmw_psy_009_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed','world','method','correct','wrong','abstain']);w.writerows(rows)
for world in sorted(set(r[1] for r in rows)):
 for method in ['passive','intervention']:
  print(world,method,np.round(np.mean([r[3:] for r in rows if r[1:3]==[world,method]],axis=0)*100,3))
