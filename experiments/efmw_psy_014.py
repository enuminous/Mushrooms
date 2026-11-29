import numpy as np
import csv
B=np.array([1,2,4,5,8,10,20,40]); E=160; R=100
# Each episode has 40 candidates and two tests per candidate; feedback is retained double-pass count.
worlds={'no_gain':(0,.03),'moderate':(.12,.03),'strong':(.24,.03),'high_decay':(.24,.10),'no_decay':(.24,0)}
rows=[]
for name,(g,d) in worlds.items():
 p=.08+g*(1-np.exp(-(np.arange(40)[None,:]%B[:,None])/4))
 ret=.8*np.exp(-d*B[:,None]); oracle=np.argmax((p*ret*.49).sum(1))
 for seed in range(8):
  rng=np.random.default_rng(seed); sums=np.zeros((R,8)); counts=np.zeros((R,8)); totals=np.zeros((5,3)); idx=np.arange(R)
  for e in range(E):
   u=rng.random((4,R,40)); truth=u[0][None,:,:]<p[:,None,:]; passed=(u[1][None,:,:]<np.where(truth,.7,.05))&(u[2][None,:,:]<np.where(truth,.7,.05))&(u[3][None,:,:]<ret[:,None,:]); t=(passed&truth).sum(2).T; f=(passed&~truth).sum(2).T
   if e<8: a=np.full(R,e)
   else: a=np.argmax(sums/np.maximum(counts,1)+np.sqrt(2*np.log(e+1)/np.maximum(counts,1)),axis=1)
   counts[idx,a]+=1; sums[idx,a]+=t[idx,a]+f[idx,a]
   choices=[a,np.zeros(R,int),np.full(R,5),rng.integers(0,8,R),np.full(R,oracle)]
   for k,c in enumerate(choices): totals[k]+=[t[idx,c].sum(),f[idx,c].sum(),B[c].sum()]
  for k,arm in enumerate(['adaptive','rapid','fixed10','random','oracle']): rows.append([name,seed,arm,*(totals[k]/(R*E))])
with open('/mnt/data/efmw_psy_014_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['world','seed','arm','true','false','block']);w.writerows(rows)
for name in worlds:
 print(name,[(a,np.round(np.mean([r[3:] for r in rows if r[0]==name and r[2]==a],axis=0),3).tolist()) for a in ['adaptive','rapid','fixed10','random','oracle']])
