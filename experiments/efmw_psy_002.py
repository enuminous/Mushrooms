import numpy as np, csv
N=4000
# Three attractors: -1, 0, +1. Evidence is noisy, intermittent and sometimes misleading.
def run(seed, target, regime, tau):
 r=np.random.default_rng(seed); x=np.full((2,N),-1.); m=np.zeros(N); noise=np.zeros(N); scores=[]
 for t in range(600):
  active=100<=t<300
  noise=.85*noise+np.sqrt(1-.85**2)*r.normal(size=N)
  z=r.normal(size=N); obs=r.random(N)<(.25 if regime=='sparse' else .8)
  sign=-1 if regime=='misleading' and 220<=t<300 else 1
  e=sign*target+1.5*noise
  if active:
   m=np.where(obs,m+(e-m)/tau,m)
   c=np.array([.9*obs*(e-x[0]),.9*(m-x[1])])
  else: c=0
  drift=-4*x*(x*x-1)*(3*x*x-1)
  x+=.01*(drift+c)+(.75 if active else .08)*.1*z
  if t in (299,599): scores.append(np.mean(x*target>.5,axis=1))
 return scores
if __name__=='__main__':
 rows=[]
 for regime in ['clean','sparse','misleading']:
  for target in [1,-1]:
   for tau in [5,20,80]:
    a=np.array([run(s,target,regime,tau) for s in [101,202,303,404]])
    v=a.mean(axis=0); d=a[:,1,1]-a[:,1,0]
    rows.append([regime,target,tau,*v.flatten(),d.mean(),d.std(ddof=1)])
 with open('/mnt/data/efmw_psy_002_results.csv','w') as f:
  w=csv.writer(f); w.writerow(['regime','target','tau','instant_end','memory_end','instant_recovery','memory_recovery','difference','seed_sd']);w.writerows(rows)
 for row in rows: print(row)
