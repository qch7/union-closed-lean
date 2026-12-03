from bd2 import *
names = ["x","y","px","py","hs","hr","hx","hy"]
def f(I): return (I[0]+I[1])/2/ONE
for (i,j,z) in [(0,43,[0,1,0,0,0,0,0,0]),(43,43,[1,1,0,0,0,0,0,0])]:
    R = relax(coeffs("cs",2,i,j),2)
    print((i,j),"lin:", {names[k]: f"{f(R.a[k]):.4e}" for k in range(8) if R.a[k] != ZERO})
    print("  quad:", {names[k]+"*"+names[l]: f"{f(R.q[k][l]):.4e}" for k in range(8) for l in range(k,8) if R.q[k][l] != ZERO})
    zz=[(v*ONE,v*ONE) for v in z]
    print("  grad at corner:", [f"{f(g):.4e}" for g in Fgrad(R, zz)], " F:", f(Fval(R,zz)))
