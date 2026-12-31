# 4. 4_crop.py WORK in.ply out.ply RADIUS HEIGHT [FADE] : drop the room; the colour of the last FADE before the edge melts into the background
import sys,pathlib;HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
S=sys.argv[1]
import numpy as np;from scene import frame0
b=open(sys.argv[2],'rb').read();e=b.index(b'end_header\n')+11;h=b[:e].decode();k=[l.split()[2] for l in h.split('\n') if l.startswith('property')];n=int(h.split('element vertex ')[1].split()[0]);a=np.frombuffer(b,'<f4',n*len(k),e).reshape(n,len(k)).copy()
f,B=frame0(S);x=(a[:,:3]-f)@B.T;op=1/(1+np.exp(-a[:,k.index('opacity')]));big=np.exp(a[:,[k.index('scale_%d'%i) for i in range(3)]]).max(1)
print('right/front/up pct',np.percentile(x[op>.3],[1,5,25,50,75,95,99],axis=0).round(1).tolist())
R=float(sys.argv[4]);UP=float(sys.argv[5]);keep=(np.hypot(x[:,0],x[:,1])<R)&(x[:,2]<UP)&(x[:,2]>-3)&(big<3)
F=float(sys.argv[6]) if len(sys.argv)>6 else 0
if F:   # change only the colour, not the opacity: thinning the edge would let hidden grains show through
    ss=lambda v,e:(lambda t:t*t*(3-2*t))(np.clip((e-v)/F,0,1))
    w=(ss(np.hypot(x[:,0],x[:,1]),R)*ss(x[:,2],UP))[:,None];ci=[k.index('f_dc_%d'%i) for i in range(3)];hi=[k.index('f_rest_%d'%i) for i in range(9)]
    a[:,ci]=a[:,ci]*w+(np.array([.86,.80,.72])-.5)/.28209479*(1-w);a[:,hi]*=w
r=np.hypot(x[:,0],x[:,1]);tb=np.median(x[(op>.5)&(r>2.2)&(r<3.2)&(x[:,1]>0),2]);keep&=~((r>.8*R)&(x[:,1]>0)&((x[:,2]>tb+.05)|(op<.5)))   # haze floating above the table in front
print('table height %.2f'%tb);print('kept',keep.sum(),'of',n);open(sys.argv[3],'wb').write(h.replace('element vertex %d'%n,'element vertex %d'%keep.sum()).encode()+a[keep].tobytes())
