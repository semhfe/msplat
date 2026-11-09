# Recovery error of experiment (a) split by final opacity (run from this folder; needs out/ copies).
import numpy as np, sys
def ply(p):
    f=open(p,'rb'); props=[]; n=0
    while True:
        l=f.readline().decode().strip()
        if l.startswith('element'): n=int(l.split()[2])
        if l.startswith('property'): props.append(l.split()[2])
        if l=='end_header': break
    return np.fromfile(f,dtype=np.dtype([(q,'<f4') for q in props]),count=n)
g=ply(sys.argv[1]); o=ply(sys.argv[2])
P=lambda a: np.stack([a['x'],a['y'],a['z']],1)
e=np.linalg.norm(P(o)-P(g),axis=1); op=1/(1+np.exp(-o['opacity']))
for lo,hi in [(0,.1),(.1,.5),(.5,1.01)]:
    m=(op>=lo)&(op<hi); print(f'opacity [{lo},{hi}) n={m.sum()} median {np.median(e[m])*100:.2f} cm rmse {np.sqrt((e[m]**2).mean())*100:.2f} cm')
