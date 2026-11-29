import numpy as np
import csv
B=np.array([1,2,4,5,8,10,20,40]); N=200; T=240
rows=[]
for seed in range(8):
 for env in ['clean','corrupted','switch']:
  rng=np.random.default_rng(seed); u=rng.random((T,N,40,5))
  for policy in ['fixed10','accepted','audit']:
   q=np.zeros((N,8)); counts=np.zeros_like(q); totals=np.zeros(4); late=np.zeros(4)
   for t in range(T):
    if policy=='fixed10': a=np.full(N,5)
    else: a=np.argmax(np.where(counts==0,1e6,q+np.sqrt(2*np.log(t+2)/np.maximum(counts,1))),axis=1)
    b=B[a]; j=np.arange(40)[None,:]%b[:,None]; p=.08+.24*(1-np.exp(-j/4)); truth=u[t,:,:,0]<p
    retained=u[t,:,:,1]<.8*np.exp(-.03*b[:,None]); prob=np.where(truth,.7,.05)
    first=u[t,:,:,2]<prob; independent=u[t,:,:,3]<prob
    corrupt=env=='corrupted' or (env=='switch' and t>=T//2)
    rho=np.where(b>=20,.95,0)[:,None] if corrupt else np.zeros((N,1))
    second=np.where(u[t,:,:,4]<rho,first,independent)
    accepted=retained&first&second
    # Independent third test uses a separate seeded stream, equally available to all policies.
    audit=np.random.default_rng(seed*100000+t+98765).random((N,40))<prob
    reward=(accepted & audit).sum(1) if policy=='audit' else accepted.sum(1)
    ix=np.arange(N); counts[ix,a]+=1; q[ix,a]+=(reward-q[ix,a])/counts[ix,a]
    v=np.array([(accepted&truth).sum(),(accepted&~truth).sum(),b.sum(),(accepted&audit&truth).sum()]); totals+=v
    if t>=T//2: late+=v
   rows.append([seed,env,policy,*(totals/(N*T)),*(late/(N*T/2))])
with open('/mnt/data/efmw_psy_015_results.csv','w') as f:
 w=csv.writer(f); w.writerow(['seed','environment','policy','true','false','block','audited_true','late_true','late_false','late_block','late_audited_true']);w.writerows(rows)
for env in ['clean','corrupted','switch']:
 for pol in ['fixed10','accepted','audit']:
  print(env,pol,np.round(np.mean([r[3:] for r in rows if r[1:3]==[env,pol]],axis=0),3))
