import numpy as np, csv
from pathlib import Path
levels=np.arange(5); p=np.array([.12,.20,.25,.17,.07]); intensity=np.array([.2,.4,.6,.8,1]); novelty=np.array([.1,.35,.6,.85,1]); coherence=np.array([.5,.65,.8,.9,.95]); names=['Experiential','Novelty','Coherence','Epistemic','EFMW']; rows=[]
for seed in range(8):
 for env in ['independent','correlated','biased_audit']:
  rng=np.random.default_rng(seed); L=300; T=150; N=40
  q=np.zeros((5,L,5)); count=np.zeros_like(q); totals=np.zeros((5,4))
  for t in range(T):
   truth=rng.random((L,5,N))<p[None,:,None]; u=rng.random((L,5,N)); v=rng.random((L,5,N)); w=rng.random((L,5,N)); shared=rng.random((L,5,N))< (0 if env=='independent' else levels[None,:,None]*.22)
   a=u<np.where(truth,.7,.05); b=np.where(shared,a,v<np.where(truth,.7,.05)); c=w<np.where(truth,.7,.05 if env!='biased_audit' else .05+levels[None,:,None]*.15); passed=a&b; audited=passed&c
   for i in range(5):
    choice=np.argmax(q[i]+np.sqrt(2*np.log(t+2)/np.maximum(count[i],1))+100*(count[i]==0),axis=1); ix=np.arange(L); tr=truth[ix,choice]; acc=(audited if i==4 else passed)[ix,choice]; reward=[intensity[choice],novelty[choice],coherence[choice],passed[ix,choice].mean(1),audited[ix,choice].mean(1)+.03*intensity[choice]][i]; count[i,ix,choice]+=1; q[i,ix,choice]+=(reward-q[i,ix,choice])/count[i,ix,choice]; totals[i]+=[(tr&acc).sum(),(~tr&acc).sum(),choice.sum(),L]
  for i,n in enumerate(names): rows.append([seed,env,n,*(totals[i,:3]/totals[i,3])])
with open(Path(__file__).with_name('efmw_psy_016_results.csv'),'w') as f:
 writer=csv.writer(f);writer.writerow(['seed','environment','controller','true','false','level']);writer.writerows(rows)
for env in ['independent','correlated','biased_audit']:
 for n in names:
  print(env,n,np.round(np.mean([r[3:] for r in rows if r[1]==env and r[2]==n],axis=0),3))
