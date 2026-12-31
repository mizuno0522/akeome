# 3. Small 3D Gaussian Splatting trainer for Apple GPUs (PyTorch MPS + a Metal tile rasteriser)
# usage: gs.py WORK/ds WORK/out STEPS MAX_SPLATS HOLDOUT   (HOLDOUT 0 = train on every photo, 9 = keep every 9th for scoring)
import sys,time,math,pathlib,numpy as np,torch,torch.nn.functional as F
from PIL import Image
D='mps'; TS=16
LIB=torch.mps.compile_shader('''
#include <metal_stdlib>
using namespace metal;
#define EV \\
 int o=pr[k]*9; float dx=p.x+.5f-s[o], dy=p.y+.5f-s[o+1]; float a=s[o+2],b=s[o+3],c=s[o+4]; \\
 float e=a*dx*dx+2*b*dx*dy+c*dy*dy; if(!(e<9.f)) continue; float q=s[o+8]*exp(-.5f*e); if(q<.002f) continue; float3 col=float3(s[o+5],s[o+6],s[o+7]);
kernel void fwd(device const float* s [[buffer(0)]],device const int* pr [[buffer(1)]],device const int* ts [[buffer(2)]],device float* out [[buffer(3)]],constant int& W [[buffer(4)]],constant int& NX [[buffer(5)]],uint2 p [[thread_position_in_grid]]){
 int t=(p.y/16)*NX+p.x/16; float T=1; float3 C=0;
 for(int k=ts[t];k<ts[t+1];k++){ EV C+=col*(q*T); T*=1-q; if(T<.004f)break; }
 int i=(p.y*W+p.x)*4; out[i]=C.x;out[i+1]=C.y;out[i+2]=C.z;out[i+3]=T; }
kernel void bwd(device const float* s [[buffer(0)]],device const int* pr [[buffer(1)]],device const int* ts [[buffer(2)]],device const float* out [[buffer(3)]],constant int& W [[buffer(4)]],constant int& NX [[buffer(5)]],device const float* gi [[buffer(6)]],device atomic<float>* gs [[buffer(7)]],uint2 p [[thread_position_in_grid]]){
 int t=(p.y/16)*NX+p.x/16; int i=(p.y*W+p.x)*4; float3 R=float3(out[i],out[i+1],out[i+2]); float3 g=float3(gi[i],gi[i+1],gi[i+2]); float T=1; int k1=ts[t+1];
 for(int k=ts[t];k<k1;k++){
  int o=pr[k]*9; float dx=p.x+.5f-s[o], dy=p.y+.5f-s[o+1]; float a=s[o+2],b=s[o+3],c=s[o+4]; float e=a*dx*dx+2*b*dx*dy+c*dy*dy; float q=0; if(e<9.f&&T>=.004f){ q=s[o+8]*exp(-.5f*e); if(q<.002f) q=0; }
  if(!simd_any(q>0)) continue;
  float3 col=float3(s[o+5],s[o+6],s[o+7]); float w=q*T; R-=col*w; float dq=q>0?dot(g,col*T-R/(1-q)):0.f; float de=-.5f*q*dq; float3 gc=g*w;
  float4 v0=simd_sum(float4(-de*2*(a*dx+b*dy),-de*2*(b*dx+c*dy),de*dx*dx,de*2*dx*dy)); float4 v1=simd_sum(float4(de*dy*dy,gc)); float v2=simd_sum(dq*q/s[o+8]);
  if(simd_is_first()){ for(int j=0;j<4;j++){ atomic_fetch_add_explicit(&gs[o+j],v0[j],memory_order_relaxed); atomic_fetch_add_explicit(&gs[o+4+j],v1[j],memory_order_relaxed);} atomic_fetch_add_explicit(&gs[o+8],v2,memory_order_relaxed); }
  T*=1-q; if(simd_all(T<.004f)) break; } }
''')
class Ras(torch.autograd.Function):
    @staticmethod
    def forward(ctx,s,pr,ts,W,H,NX):
        out=torch.empty(H*W*4,device=D); LIB.fwd(s,pr,ts,out,W,NX,threads=(W,H)); ctx.save_for_backward(s,pr,ts,out); ctx.d=(W,H,NX); return out.view(H,W,4)
    @staticmethod
    def backward(ctx,g):
        s,pr,ts,out=ctx.saved_tensors; W,H,NX=ctx.d; gs=torch.zeros_like(s); LIB.bwd(s,pr,ts,out,W,NX,g.contiguous(),gs,threads=(W,H),group_size=(16,16)); return gs,None,None,None,None,None
def rotm(q):
    w,x,y,z=F.normalize(q,dim=1).unbind(1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).view(-1,3,3)
def render(P,R,t,K,W,H,sh=True):
    fx,fy,cx,cy=K; X=P['x']@R.T+t; z=X[:,2].clamp_min(.05); iz=1/z
    u=fx*X[:,0]*iz+cx; v=fy*X[:,1]*iz+cy
    L=(R@rotm(P['q']))*P['s'].exp()[:,None,:]                          # camera-frame factor
    j0=(fx*iz)[:,None]*(L[:,0]-(X[:,0]*iz)[:,None]*L[:,2]); j1=(fy*iz)[:,None]*(L[:,1]-(X[:,1]*iz)[:,None]*L[:,2])
    a=(j0*j0).sum(1)+.15; b=(j0*j1).sum(1); c=(j1*j1).sum(1)+.15; det=(a*c-b*b).clamp_min(1e-6)
    col=.5+.28209479*P['c']
    if sh:
        cam=-(R.T@t); d=F.normalize(P['x']-cam,dim=1).detach(); B=.48860251*torch.stack([-d[:,1],d[:,2],-d[:,0]],1); col=col+torch.einsum('nck,nk->nc',P['h'],B)
    s=torch.stack([u,v,c/det,-b/det,a/det,*col.clamp_min(0).unbind(1),torch.sigmoid(P['o']).clamp(1e-5,.995)],1)
    with torch.no_grad():
        NX,NY=(W+15)//16,(H+15)//16; al=s[:,8]; m=(2*torch.log((al/.002).clamp_min(1))).clamp(max=9).sqrt(); rx=m*a.sqrt(); ry=m*c.sqrt()
        ok=(X[:,2]>.1)&(al>.003)&(u+rx>0)&(u-rx<W)&(v+ry>0)&(v-ry<H)&(rx<4*W); ix=ok.nonzero()[:,0]; ix=ix[torch.argsort(X[ix,2])]
        lo=lambda q,n:(q/16).floor().clamp(0,n-1).int()
        x0,x1,y0,y1=lo((u-rx)[ix],NX),lo((u+rx)[ix],NX),lo((v-ry)[ix],NY),lo((v+ry)[ix],NY); w=x1-x0+1; n=w*(y1-y0+1); cs=torch.cumsum(n,0).int(); tot=int(cs[-1]); r=torch.arange(len(ix),device=D,dtype=torch.int32)
        rr=torch.repeat_interleave(r,n); off=torch.arange(tot,device=D,dtype=torch.int32)-(cs-n)[rr]; ww=w[rr]; tile=(y0[rr]+off//ww)*NX+x0[rr]+off%ww
        key=torch.sort(tile*len(ix)+rr)[0]; tl=key//len(ix); pr=ix[(key-tl*len(ix)).long()].int(); ts=torch.searchsorted(tl.contiguous(),torch.arange(NX*NY+1,device=D,dtype=torch.int32)).int()
    s2=s; out=Ras.apply(s2,pr,ts,W,H,NX); return out,tot
def save(P,f):
    A=[P['x'],torch.zeros_like(P['x']),P['c'],P['h'].reshape(-1,9),P['o'][:,None],P['s'],F.normalize(P['q'],dim=1)]; a=torch.cat(A,1).detach().cpu().numpy().astype('<f4')
    n=['x','y','z','nx','ny','nz']+['f_dc_%d'%i for i in range(3)]+['f_rest_%d'%i for i in range(9)]+['opacity']+['scale_%d'%i for i in range(3)]+['rot_%d'%i for i in range(4)]
    open(f,'wb').write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(a)+''.join('property float %s\n'%k for k in n)+'end_header\n').encode()+a.tobytes())
g1=torch.exp(-(torch.arange(11.)-5)**2/4.5).to(D); g1=g1/g1.sum(); KX=g1.view(1,1,1,11).repeat(15,1,1,1); KY=g1.view(1,1,11,1).repeat(15,1,1,1)
def ssim(a,b):
    a=a.permute(2,0,1);b=b.permute(2,0,1); s=torch.cat([a,b,a*a,b*b,a*b])[None]; m=F.conv2d(F.conv2d(s,KX,groups=15),KY,groups=15)[0]; ma,mb,aa,bb,ab=m.split(3); va=aa-ma*ma;vb=bb-mb*mb;c=ab-ma*mb
    return (((2*ma*mb+1e-4)*(2*c+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))).mean()
def data(ds):
    z=np.load(ds+'/cams.npz'); T=lambda a:torch.tensor(a,dtype=torch.float32,device=D)
    return z,[(str(n),T(R),T(t),torch.from_numpy(np.array(Image.open(ds+'/images/'+str(n)).convert('RGB')))) for n,R,t in zip(z['names'],z['R'],z['t'])],z['K'],int(z['wh'][0]),int(z['wh'][1])
def main():
    ds,outd,N,CAP,hold=sys.argv[1],pathlib.Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); outd.mkdir(exist_ok=True); torch.manual_seed(0); np.random.seed(0)
    r,V,K0,W0,H0=data(ds); X=r['X']; C=r['C']/255.
    cen=np.array([(-v[1].T@v[2]).cpu().numpy() for v in V]); ext=np.linalg.norm(cen-cen.mean(0),axis=1).max()*1.1; ok=np.linalg.norm(X-np.median(X,0),axis=1)<ext*12; X,C=X[ok],C[ok]
    ex=np.repeat(X,2,0)+np.random.randn(len(X)*2,3)*ext*.02; X=np.r_[X,ex]; C=np.r_[C,np.repeat(C,2,0)]
    x=torch.tensor(X,dtype=torch.float32,device=D); dd=torch.cat([torch.cdist(q,x).topk(4,largest=False)[0][:,1:].pow(2).mean(1).sqrt() for q in x.split(2000)]).clamp(1e-4*ext,.1*ext)
    n=len(x); P=dict(x=x,s=dd.log()[:,None].repeat(1,3),q=torch.tensor([[1.,0,0,0]],device=D).repeat(n,1),o=torch.full((n,),-1.4,device=D),c=torch.tensor((C-.5)/.28209479,dtype=torch.float32,device=D),h=torch.zeros(n,3,3,device=D))
    LR=dict(x=1.6e-4*ext,s=5e-3,q=1e-3,o=.03,c=2.5e-3,h=2.5e-4); P={k:v.requires_grad_() for k,v in P.items()}; M={k:[torch.zeros_like(v),torch.zeros_like(v)] for k,v in P.items()}
    test=set(range(4,len(V),hold)) if hold else set(); tr=[i for i in range(len(V)) if i not in test]
    E=torch.zeros(len(V),12,device=D,requires_grad=True); oE=torch.optim.Adam([E],lr=1e-3)      # exposure gain/offset, small pose correction
    print('views',len(V),'ext',ext,'init',n,'test',sorted(test),flush=True); t0=time.time(); order=[]; el=0
    def cam(i,sc):
        w=E[i,6:9]*.1; z=torch.zeros((),device=D); S=torch.stack([z,-w[2],w[1],w[2],z,-w[0],-w[1],w[0],z]).view(3,3); return (torch.eye(3,device=D)+S+.5*S@S)@V[i][1],V[i][2]+E[i,9:12]*.1*ext
    def gt(i,sc):
        im=V[i][3].to(D).float()/255
        return im if sc==1 else F.interpolate(im.permute(2,0,1)[None],scale_factor=1/sc,mode='area')[0].permute(1,2,0)
    cache={}
    for it in range(1,N+1):
        sc=3 if it<=N*.15 else (2 if it<=N*.3 else 1); W,H=W0//sc,H0//sc; K=K0/sc
        if not order: order=list(np.random.permutation(tr))
        i=int(order.pop()); g=gt(i,sc); 
        if sc<3: CW,CH=800,608; ox,oy=np.random.randint(0,W-CW+1),np.random.randint(0,H-CH+1); g=g[oy:oy+CH,ox:ox+CW]; K=K-np.array([0,0,ox,oy]); W,H=CW,CH
        R,t=cam(i,sc) if it>500 else (V[i][1],V[i][2])
        out,tot=render(P,R,t,K,W,H,it>1000); img=out[...,:3]
        if it>300: img=img*E[i,:3].exp()+E[i,3:6]
        l1=(img-g).abs().mean(); loss=.8*l1+.2*(1-ssim(img,g))+.01*torch.sigmoid(P['o']).mean()+.01*(P['s'].exp()/ext).mean()+(1e-3*(E**2).sum())
        for p in P.values(): p.grad=None
        oE.zero_grad(); loss.backward()
        with torch.no_grad():
            lx=LR['x']*(.01**(it/N))
            for k,p in P.items():
                gd=torch.nan_to_num(p.grad) if p.grad is not None else torch.zeros_like(p); m,v=M[k]; m.mul_(.9).add_(gd,alpha=.1); v.mul_(.999).addcmul_(gd,gd,value=.001)
                p.addcdiv_(m/(1-.9**it),(v/(1-.999**it)).sqrt()+1e-15,value=-(lx if k=='x' else LR[k]))
            oE.step(); P['s'].clamp_(max=math.log(ext*1.5))
            if it<N*.85:   # exploration noise for faint splats
                op=torch.sigmoid(P['o']); nz=torch.sigmoid(-100*(op-.005)); mk=nz>1e-3
                if it%5==0: P['x'].add_(torch.randn_like(P['x'])*P['s'].exp().mean(1,True)*(nz*mk*lx*2e4/ext*.05)[:,None])
            if it%100==0 and 500<=it<N*.8:
                op=torch.sigmoid(P['o']); dead=(op<.005).nonzero()[:,0]; nadd=min(CAP-len(op),int(len(op)*.05)) ; pw=op.clone(); pw[dead]=0; pw=pw.cpu().numpy(); pw/=pw.sum()
                src=torch.tensor(np.random.choice(len(pw),len(dead)+max(0,nadd),p=pw),device=D); o2=1-(1-op[src]).clamp_min(1e-4).sqrt(); lo=torch.logit(o2.clamp(1e-4,.99)); P['o'][src]=lo
                new={k:P[k][src].clone() for k in P}; new['x']=new['x']+torch.einsum('nij,nj->ni',rotm(new['q']),torch.randn_like(new['x'])*new['s'].exp()*.7); new['o']=lo; new['s']=new['s']-.12; nd=len(dead)
                for k in P:
                    p=P[k].detach(); m,v=M[k]; m[src]=0; p[dead]=new[k][:nd]; m[dead]=0; v[dead]=0
                    if nadd>0: p=torch.cat([p,new[k][nd:]]); zr=torch.zeros_like(new[k][nd:]); M[k]=[torch.cat([m,zr]),torch.cat([v,zr])]
                    P[k]=p.clone().requires_grad_()
        if it%50==0: torch.mps.synchronize()
        if it%500==0 or it in(20,100):
            mse=[]
            with torch.no_grad():
                for j in sorted(test):
                    o,_=render(P,V[j][1],V[j][2],K0/3,W0//3,H0//3); G=gt(j,3); a=o[...,:3]; f=(G.mean((0,1))/a.mean((0,1)).clamp_min(1e-3)); mse.append(float(-10*torch.log10(((a*f).clamp(0,1)-G).pow(2).mean())))
            print(it,'%.0fs'%(time.time()-t0),'n',len(P['x']),'pairs',tot,'l1 %.4f'%float(l1.detach()),'test',[round(m,2) for m in mse],'mem %.1f'%(torch.mps.driver_allocated_memory()/1e9),flush=True)
        if it%2000==0 or it==N: save(P,outd/('export_%d.ply'%it)); np.save(outd/'E.npy',E.detach().cpu().numpy())
        if it%200==0: torch.mps.empty_cache()
    with torch.no_grad():
        for j in list(sorted(test))+[0,8,20]: Image.fromarray((torch.cat([render(P,V[j][1],V[j][2],K0,W0,H0)[0][...,:3].clamp(0,1),gt(j,1)],1).cpu().numpy()*255).astype(np.uint8)).save(outd/('cmp_%02d.jpg'%j),quality=90)
if __name__=='__main__': main()
