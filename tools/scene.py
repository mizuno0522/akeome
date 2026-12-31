# shared: read a .ply and find the scene centre and directions.  usage: scene.py WORK  (prints photo angles)
import numpy as np,torch
def loadply(p,D='mps'):
    b=open(p,'rb').read();e=b.index(b'end_header\n')+11;h=b[:e].decode().split('\n');n=[int(l.split()[2]) for l in h if l.startswith('element vertex')][0];k=[l.split()[2] for l in h if l.startswith('property')]
    a=torch.tensor(np.frombuffer(b,'<f4',n*len(k),e).reshape(n,len(k)).copy(),device=D);g=lambda *q:a[:,[k.index(x) for x in q]]
    return dict(x=g('x','y','z'),c=g(*['f_dc_%d'%i for i in range(3)]),h=g(*['f_rest_%d'%i for i in range(9)]).reshape(-1,3,3),o=g('opacity')[:,0],s=g(*['scale_%d'%i for i in range(3)]),q=g(*['rot_%d'%i for i in range(4)]))
def frame0(S):
    z=np.load(S+'/ds/cams.npz');R,t=z['R'],z['t'];c=np.array([-r.T@q for r,q in zip(R,t)]);d=R[:,2];P=np.eye(3)-d[:,:,None]*d[:,None,:]
    f=np.linalg.solve(P.sum(0),np.einsum('nij,nj->i',P,c))
    rt=R[:,0];U=np.linalg.svd(rt)[2][2];U*=np.sign(U@-R[:,1].mean(0))      # up = perpendicular to all cameras' right axes
    v=c[[0,1,32]].mean(0)-f;v-=U*(v@U);v/=np.linalg.norm(v);r=np.cross(U,v)*1.;r*=np.sign(r@R[0][0]);return f,np.stack([r,v,U])
if __name__=='__main__':
    import sys;f,B=frame0(sys.argv[1]);z=np.load(sys.argv[1]+'/ds/cams.npz');print(f,B)
    for n,R,t in zip(z['names'],z['R'],z['t']):
        p=B@(-R.T@t-f);L=np.linalg.norm(p);print(n[4:8],'az %d el %d d %.1f'%(np.degrees(np.arctan2(p[0],p[1])),np.degrees(np.arcsin(p[2]/L)),L),end=' | ')
