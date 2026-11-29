import numpy as np
import csv
# Synthetic candidate hypotheses; true candidates have stronger test statistics.
# All arms share candidates and test observations within each seed.
rows=[]
for seed in range(8):
 r=np.random.default_rng(seed); n=10000
 truth=r.random((n,40))<.1
 discovery=r.normal(0,1,(n,40))+2*truth
 validation=r.normal(0,1,(n,40))+2*truth
 for name,k,rep in [('ordinary',10,False),('elevated',40,False),('verified',40,True),('budget_matched',20,True)]:
  t=truth[:,:k]; d=discovery[:,:k]>1.645
  a=d & (validation[:,:k]>1.645) if rep else d
  tp=(a&t).sum(); fp=(a&~t).sum()
  rows.append([seed,name,n,tp,fp,int(d.sum()) if rep else 0,n*k])
with open('/mnt/data/efmw_psy_010_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed','arm','trials','true','false','replication_tests','initial_tests']);w.writerows(rows)
for name in dict.fromkeys(x[1] for x in rows):
 a=np.array([x[2:] for x in rows if x[1]==name]).sum(0); n,t,f,v,k=a;print(name,t/n,f/n,f/(t+f), (v+k)/n)
