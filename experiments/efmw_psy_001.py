import numpy as np
N=1000
# Double well: initial belief -1, externally supplied target +1.
# Common random numbers across arms; memory integrates noisy evidence.
def run(arm,target=1):
 r=np.random.default_rng(20261128); x=np.full(N,-1.); m=np.zeros(N); out=[]
 for t in range(600):
  active=100<=t<300; z=r.normal(size=N); e=target+1.5*r.normal(size=N)
  if active: m=.97*m+.03*e
  correction=0
  if active and arm=='C': correction=.65*(e-x)
  if active and arm=='D': correction=.65*(m-x)
  sigma=.12 if arm=='A' or not active else .95
  x+=.02*(x-x**3+correction)+sigma*np.sqrt(.02)*z
  if t in [99,299,599]: out.append((float(np.mean(x*target>0)),float(np.mean((x-target)**2))))
 return out
if __name__=='__main__':
 for a in 'ABCD': print(a,run(a), 'unchanged target',run(a,-1))
