# 6. one-file 3D viewer.  usage: 6_viewer.py WORK ply out.html music.m4a
import sys,pathlib;HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
S=sys.argv[1]
import numpy as np,base64,torch;from scene import loadply,frame0
P={k:v.double().numpy() for k,v in loadply(sys.argv[2],'cpu').items()};f,B=frame0(S)
x=(P['x']-f)@B.T;q=P['q']/np.linalg.norm(P['q'],axis=1,keepdims=True);w,a,b,c=q.T
M=np.stack([1-2*(b*b+c*c),2*(a*b-w*c),2*(a*c+w*b),2*(a*b+w*c),1-2*(a*a+c*c),2*(b*c-w*a),2*(a*c-w*b),2*(b*c+w*a),1-2*(a*a+b*b)],1).reshape(-1,3,3)
L=np.einsum('ij,njk->nik',B,M)*np.exp(P['s'])[:,None,:];C=L@L.transpose(0,2,1);op=1/(1+np.exp(-P['o']))
cam=f+B[1]*5.6+B[2]*3;d=P['x']-cam;d/=np.linalg.norm(d,axis=1,keepdims=True);Y=.48860251*np.stack([-d[:,1],d[:,2],-d[:,0]],1)
col=(.5+.28209479*P['c']+np.einsum('nck,nk->nc',P['h'],Y)).clip(0,1);k=(op>.02)&(np.linalg.norm(x,axis=1)<40);print('splats',k.sum())
F=np.concatenate([x[k],C[k][:,[0,0,0,1,1,2],[0,1,2,1,2,2]]],1).astype('<f4');U=(np.c_[col[k],op[k]]*255+.5).astype(np.uint8);b64=lambda z:base64.b64encode(z.tobytes()).decode()
open(sys.argv[3],'w').write(open(HERE/'viewer.html').read().replace('@@F',b64(F)).replace('@@U',b64(U)).replace('@@A',base64.b64encode(open(sys.argv[4],'rb').read()).decode()))
