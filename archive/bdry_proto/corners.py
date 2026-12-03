import numpy as np
from fractions import Fraction as Fr
Z = np.load("cp19_clean_certs_0383180.npz")
for nm in ["Lfl","cs","gt","chi"]:
    P=Z[nm+"_P"]; S=Z[nm+"_S"]; ph=Z[nm+"_phi"]; w=Z[nm+"_w"]; v=Z[nm+"_v"] if nm+"_v" in Z.files else np.zeros(45)
    print(nm, "P00",P[0,0],"P0,44",P[0,44],"P44,44",P[44,44],"P0,1",P[0,1],"P1,1",P[1,1], "phi0",ph[0],"phi44",ph[44],"phi1",ph[1],"phi43",ph[43])
    print("   S00",S[0,0],"S0,44",S[0,44],"S44,44",S[44,44]," w0",w[0],"w44",w[44]," v0",v[0],"v44",v[44], "minw",w.min(),"minv",v.min())
