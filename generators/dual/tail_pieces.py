from mpmath import mp, mpf, log
from fractions import Fraction as Fr
import math, json, os
mp.dps=50
c42=Fr(382885259,10**9); t0=Fr(83,250); delta=Fr(3,10); Hc=Fr(21,25)
L=Fr(33083,50000000); cs=Fr(94691,2000000); chi=Fr(36061,2000000); Hmax=Fr(480129,500000)
aA=Fr(964636,10**6); aB=Fr(35364,10**6)
tA=Fr(4174739,10**7); tB1=Fr(666112,10**7); tB2=Fr(2905759,10**7); Cb=-Fr(797830,10**9)
kap=(c42-t0)*aA*cs; capB=aB*chi
nu=[Fr(a,10**9) for a in (138322,53195,114711,87027,111819,89106)]
cxs=[221,233,245,245,257,269]; cys=[184,196,208,221,233,245]
ys=[Fr(c,600) for c in cys]
chat=[Fr(775539046977,10**12),Fr(777082167291,10**12),Fr(38955964591,5*10**10),Fr(94825036543,125*10**9),Fr(152449984091,2*10**11),Fr(383097549223,5*10**11)]
Lam=(aA+aB)*L+sum(nu)
G12=10**13
def lnlo(q):   # rational lower bound of ln q
    return Fr(math.floor(log(mpf(q.numerator)/q.denominator)*G12)-2,G12)
def lnhi(q):
    return Fr(math.ceil(log(mpf(q.numerator)/q.denominator)*G12)+2,G12)
def lin_coeffs(p):
    """Lin(t) on piece with p = number of y_r that are <= left end (min(t,y_r)=y_r for r<p): returns (slope, intercept)"""
    slope=-Lam; icpt=Fr(0)
    for r in range(6):
        if r<p: icpt+=nu[r]*chat[r]*ys[r]
        else: slope+=nu[r]*chat[r]
    return slope,icpt
l1=lnlo(1-tB1); h1=lnhi(1-tB1); l2=lnlo(1-tB2); h2=lnhi(1-tB2); lA=lnlo(1-tA)
Fm_lb_B2 = -tB2-(1-tB2)*h2      # Fm(tB2) >= 
Fm_ub_B1 = -tB1-(1-tB1)*l1      # Fm(tB1) <= 
Fm_ub_B2 = -tB2-(1-tB2)*l2
Fm_lb_B1 = -tB1-(1-tB1)*h1
BL = capB*tB1 - Cb*(tB2-tB1) + kap*(Fm_lb_B2 - Fm_ub_B1)   # lower bound of Bint(tB2)
BU = capB*tB1 - Cb*(tB2-tB1) + kap*(Fm_ub_B2 - Fm_lb_B1)   # upper bound of Bint(tB2)=Bint(1)
print("BL",float(BL),"BU",float(BU))
# pieces: (left,right,type,p)
brk=[Fr(0),tB1,tB2]+ys+[tA,Fr(1)]
pieces=[]
pieces.append((Fr(0),tB1,"R1",0))
pieces.append((tB1,tB2,"R2",0))
pts=[tB2]+ys+[tA]
for i in range(len(pts)-1):
    pieces.append((pts[i],pts[i+1],"R3",i))     # p = number of y_r <= left : tB2<y0 -> p=0; [y0,y1]-> p=1 ...
pieces.append((tA,Fr(1),"R4",6))
def val(piece,a_lnlo,a,t):
    l,r,ty,p=piece; s,ic=lin_coeffs(p)
    if ty=="R1":
        return s*t+ic + kap*t + kap*((1-t)*a_lnlo-(t-a)) + capB*t
    if ty=="R2":
        return s*t+ic + capB*tB1 - Cb*(t-tB1) + kap*(tB1+(1-tB1)*l1)
    if ty=="R3":
        return s*t+ic + kap*t + kap*((1-t)*a_lnlo-(t-a)) + BL
    if ty=="R4":
        return s*t+ic + kap*tA + kap*(1-t)*lA + BL
# choose tangent point a for convex pieces: minimise G numerically
def Gnum(piece,t):
    l,r,ty,p=piece; s,ic=lin_coeffs(p); tt=mpf(t.numerator)/t.denominator
    f=lambda x: mpf(x.numerator)/x.denominator
    if ty=="R1": return f(s)*tt+f(ic)+f(kap)*(tt+(1-tt)*log(1-tt))+f(capB)*tt
    if ty=="R3": return f(s)*tt+f(ic)+f(kap)*(tt+(1-tt)*log(1-tt))+f(BL)
    return None
res=[]; Mc=None; table=[]
for pc in pieces:
    l,r,ty,p=pc
    if ty in("R1","R3"):
        best=min((Gnum(pc,l+(r-l)*Fr(i,2000)),i) for i in range(2001))[1]
        a=l+(r-l)*Fr(best,2000); a=Fr(round(a*10**5),10**5); a=min(max(a,l),r)
        al=lnlo(1-a)
    else: a=None; al=None
    v=min(val(pc,al,a,l),val(pc,al,a,r))
    table.append((float(l),float(r),ty,p,None if a is None else str(a),float(v)))
    Mc=v if Mc is None else min(Mc,v)
    res.append((pc,a,al))
for t in table: print(t)
Mc=Fr(math.floor(Mc*10**12),10**12)
print("Mc",float(Mc))
E=capB+sum(nu[r]*chat[r] for r in range(6))
Constlb=sum(nu[r]*(1-Fr(cxs[r],600))*delta for r in range(6))-Hc*BU
# NB Const(N) >= sum nu (1-x)delta - Hc*Bint(1)
M=Mc-E/1300
print("E",float(E),"Constlb",float(Constlb),"margin",float(Constlb+Hmax*M))
CBlb=(aA+aB)*Fr(152303,10**7)-(1-c42)*aA*cs*(-lA)
print("CBlb",float(CBlb))
json.dump({"pieces":[[str(pc[0]),str(pc[1]),pc[2],pc[3],None if a is None else str(a),None if al is None else str(al)] for pc,a,al in res],
           "Mc":str(Mc),"M":str(M),"E":str(E),"BL":str(BL),"BU":str(BU)},open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tail_pieces.json"),"w"))
