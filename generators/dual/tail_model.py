from mpmath import mp, mpf, log, exp, floor
from fractions import Fraction as Fr
mp.dps = 40
c42=mpf(382885259)/10**9; t0=mpf(83)/250; delta=mpf(3)/10; Hc=mpf(21)/25
L=mpf(33083)/50000000; cs=mpf(94691)/2000000; gt=mpf(152303)/10000000; chi=mpf(36061)/2000000; Hmax=mpf(480129)/500000
aA=mpf(964636)/10**6; aB=mpf(35364)/10**6
tA=mpf(4174739)/10**7; tB1=mpf(666112)/10**7; tB2=mpf(2905759)/10**7; Cb=-mpf(797830)/10**9
kap=(c42-t0)*aA*cs; capB=aB*chi
NWF=[(138322,221,184),(53195,233,196),(114711,245,208),(87027,245,221),(111819,257,233),(89106,269,245)]
nu=[mpf(a)/10**9 for a,_,_ in NWF]; xs=[mpf(b)/600 for _,b,_ in NWF]; ys=[mpf(c)/600 for _,_,c in NWF]
import sys
N0=int(sys.argv[1]) if len(sys.argv)>1 else 1300
# constant chat_r = 1-(1-x+1/N0)^(1/y)  (valid for all N>=N0)
chat=[1-(1-x+mpf(1)/N0)**(1/y) for x,y in zip(xs,ys)]
print("chat",[float(c) for c in chat])
Lam=(aA+aB)*L+sum(nu)
def ub(t):
    if t<=tB1: return capB
    if t<tB2: return -Cb+kap*log(1-t)
    return mpf(0)
def Fm(t): # integral of log(1-u) from 0..t = -( (1-t)(log(1-t)-1) ) -1 ... compute: int_0^t log(1-u)du = -[(1-t)log(1-t)-(1-t)] + (-1)?? use F(a)=a log a - a: int_{1-t}^{1} log = F(1)-F(1-t)
    a=1-t; return (-1)-( a*log(a)-a)
def Bc(t):
    if t<=tB1: return capB*t
    r=capB*tB1
    t2=min(t,tB2)
    r+= -Cb*(t2-tB1)+kap*(Fm(t2)-Fm(tB1))
    return r
def aLB(t):
    c=min(t,tA); return c+(1-t)*log(1-c)
def G(t):
    return -Lam*t+sum(n*c*min(t,y) for n,c,y in zip(nu,chat,ys))+kap*aLB(t)+Bc(t)
import numpy as np
ts=[mpf(i)/20000 for i in range(0,20001)]
vals=[G(t) for t in ts]
Mc=min(vals); tm=ts[vals.index(Mc)]
E=capB+sum(n*c for n,c in zip(nu,chat))
Constlb=sum(n*(1-x)*delta for n,x in zip(nu,xs))-Hc*Bc(mpf(1))
CBlb=(aA+aB)*gt-(1-c42)*aA*cs*(-log(1-tA))
print("Mc",float(Mc),"at",float(tm),"E",float(E),"CBlb",float(CBlb))
print("Constlb",float(Constlb))
print("net margin", float(Constlb+Hmax*(Mc-E/N0)))
