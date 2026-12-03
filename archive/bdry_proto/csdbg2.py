from bd2 import *
R = relax(coeffs("cs",2,0,43),2)
e = Fr(1, 2**40)
Z = atoms(0,43,Fr(0),e,1-e,Fr(1))
D = Fgrad(R, Z)
names = ["x","y","px","py","hs","hr","hx","hy"]
for k in range(8): print(names[k], Z[k], D[k])
print("lower", box_lower(R, Z))
