# checks the hand-written gradients against numerical ones (with the speed cut-offs switched off)
import re,pathlib;src=(pathlib.Path(__file__).resolve().parent/'gs.py').read_text()
for a,b in (('e<9.f','e<40.f'),('q<.002f','q<1e-9f'),('T<.004f','T<1e-7f'),('T>=.004f','T>=1e-7f'),('clamp(max=9).sqrt','clamp(min=40).sqrt')): src=src.replace(a,b)
exec(src.split("if __name__=='__main__'")[0])
torch.manual_seed(1);n=40
P=dict(x=torch.randn(n,3,device=D)*.6+torch.tensor([0,0,4.],device=D),s=torch.randn(n,3,device=D)*.3-1.5,q=torch.randn(n,4,device=D),o=torch.randn(n,device=D),c=torch.randn(n,3,device=D)+.5,h=torch.zeros(n,3,3,device=D));P={k:v.requires_grad_() for k,v in P.items()}
R=torch.eye(3,device=D);t=torch.zeros(3,device=D);K=[80.,80,32,24];w=torch.randn(48,64,3,device=D)
f=lambda:(render(P,R,t,K,64,48,False)[0][...,:3]*w).sum()
f().backward()
for k in 'xsqoc':
    d=torch.randn_like(P[k]);e=2e-3
    with torch.no_grad():
        P[k]+=e*d;a=f();P[k]-=2*e*d;b=f();P[k]+=e*d
    print(k,'numeric %.3f analytic %.3f'%(float((a-b)/(2*e)),float((P[k].grad*d).sum())))
