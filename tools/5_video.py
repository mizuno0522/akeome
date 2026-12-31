# 5. 5_video.py WORK ply stills|video out [W H fps]
import sys,pathlib;HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
S=sys.argv[1]
import subprocess,time;from gs import *;from scene import loadply,frame0
P=loadply(sys.argv[2]);mode,out=sys.argv[3:5];W,H,FPS=[int(v) for v in (sys.argv[5:8] or (1920,1080,30))];T=44.
f,B=frame0(S)                    # focus point, rows: right, front(towards viewer), up
# one slow take: from the front-left to the front, eased at both ends, a little closer at the end
A0=np.array([-36,28,6.6, .05,0,.30,1.24]);A1=np.array([1,26,6.0, .22,0,.30,1.28])
def path(t):
    e=.18;u=min(max(t/T,0),1);v=1/(1-e)   # constant speed with soft start and stop
    w=v*u*u/(2*e) if u<e else (1-v*(1-u)**2/(2*e) if u>1-e else v*(u-e/2));return A0+(A1-A0)*w
def cam(t):
    az,el,d,a,b,c,z=path(t);az,el=np.radians([az,el]);tg=f+np.array([a,b,c])@B;p=tg+d*np.array([np.sin(az)*np.cos(el),np.cos(az)*np.cos(el),np.sin(el)])@B
    fw=(tg-p)/np.linalg.norm(tg-p);rt=np.cross(fw,B[2]);rt/=np.linalg.norm(rt);dn=np.cross(fw,rt);R=np.stack([rt,dn,fw]);return R,-R@p,z
BG=torch.tensor([.86,.80,.72],device=D)   # cream paper behind the cropped scene
ten=lambda a:torch.tensor(a,dtype=torch.float32,device=D)
def shot(t):
    R,tt,z=cam(t);F_=H*z
    with torch.no_grad(): o,_=render(P,ten(R),ten(tt),(F_,F_,W/2,H/2),W,H)
    return ((o[...,:3]+o[...,3:]*BG).clamp(0,1)*255+.5).byte().cpu().numpy()
if mode=='stills':
    t0=time.time();fr=[shot(t) for t in (0,8,14,20,26,32,38,44)];print('%.2fs/frame'%((time.time()-t0)/8));Image.fromarray(np.concatenate([np.concatenate(fr[i:i+2],1) for i in range(0,8,2)])).save(out,quality=90)
else:
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W,H),'-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE)
    for k in range(int(T*FPS)): p.stdin.write(shot(k/FPS).tobytes())
    p.stdin.close();sys.exit(p.wait())
