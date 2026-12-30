import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from collections import defaultdict
from scipy.linalg import solve

def atomkind(a):
    return a.GetSymbol()+("a" if a.GetIsAromatic() else str(a.GetHybridization()))

def shell(a):
    return ".".join(sorted(str(b.GetBondTypeAsDouble())+atomkind(b.GetOtherAtom(a)) for b in a.GetBonds()))

def polar_context(a):
    z = a.GetSymbol()
    if z=="O" and a.GetDegree()==1 and a.GetTotalNumHs()==0:
        c = a.GetNeighbors()[0]
        others = [n.GetSymbol() for n in c.GetNeighbors() if n.GetIdx()!=a.GetIdx()]
        if c.GetSymbol()!="C":
            return "oxo"+c.GetSymbol()
        if "N" in others:
            return "amideO"
        if "O" in others:
            return "esterO"
        return "ketoneO"
    acyl = False
    aryl = False
    for n in a.GetNeighbors():
        aryl = aryl or n.GetIsAromatic()
        if n.GetSymbol() in ("C","S","P"):
            if any(b.GetBondTypeAsDouble()==2 and b.GetOtherAtom(n).GetSymbol()=="O" for b in n.GetBonds()):
                acyl = True
    if a.GetIsAromatic():
        return z+"ring"+str(int(a.GetTotalNumHs()>0))
    return z+("acyl" if acyl else "aryl" if aryl else "alkyl")+str(int(a.GetTotalNumHs()>0))

def features(s):
    m = Chem.MolFromSmiles(s)
    d = defaultdict(float)
    d["area"] = 0.045*rd.CalcLabuteASA(m)
    d["psa"] = 0.065*rd.CalcTPSA(m)
    d["acc"] = 1.45*rd.CalcNumHBA(m)
    d["don"] = 1.8*rd.CalcNumHBD(m)
    d["rot"] = 0.22*rd.CalcNumRotatableBonds(m)
    d["ring"] = 0.38*rd.CalcNumRings(m)
    simple = all(a.GetSymbol() not in ("N","O") for a in m.GetAtoms())
    for a in m.GetAtoms():
        z = a.GetSymbol()
        pol = z in ("N","O","P","S")
        h = a.GetTotalNumHs()
        aro = int(a.GetIsAromatic())
        t = "%s:%d:%s:%d" % (z,aro,a.GetHybridization(),a.GetFormalCharge())
        d["elem"+z] += 1.25 if pol else 0.55
        d["type"+t] += 0.85 if pol else 0.36
        d["hyd"+t+str(h)] += 0.9 if pol else 0.17
        d["env"+t+"="+shell(a)] += 0.77 if pol else 0.22
        if z in ("N","O"):
            ctx = polar_context(a)
            d["context"+ctx] += 1.35 if ctx=="amideO" else 0.42
            if z=="N":
                if a.GetFormalCharge()!=0:
                    kind = "charged"
                elif a.GetIsAromatic():
                    kind = "pyridinelike" if not h and a.GetDegree()==2 else "pyrrolelike"
                elif "acyl" in ctx:
                    kind = "acyl"
                elif any(b.GetBondTypeAsDouble()>=2 for b in a.GetBonds()):
                    kind = "unsaturated"
                else:
                    kind = "amine"
                d["nitrogen"+kind] += 0.84
                if kind in ("amine","pyridinelike","unsaturated"):
                    d["baseN"] += 0.92
                    d["hasBaseN"] = 0.46
            if h:
                near = sum(max(n.GetDegree()-2,0) for n in a.GetNeighbors())
                d["crowd"+z] += 0.28*near
        if simple:
            d["local"+t+"="+shell(a)] += 1.0
        d["has"+z] = 1.0 if pol else 0.52
    d["small"] = 0.65*max(0,5-m.GetNumHeavyAtoms())
    d["nonpolar"] = 1.15*int(not (d["hasN"] or d["hasO"]))
    for b in m.GetBonds():
        i,j = b.GetBeginAtom(), b.GetEndAtom()
        e,f = sorted((i.GetSymbol(),j.GetSymbol()))
        key = e+":"+str(b.GetBondType())+":"+f
        d["bond"+key] += 0.25 if e==f=="C" else 0.85
        d["pair"+str(sorted((atomkind(i),atomkind(j))))+str(b.GetBondType())] += 0.42
    return d

def design(rows, keys):
    index = {k:i for i,k in enumerate(keys)}
    x = np.zeros((len(rows),len(keys)))
    for i,row in enumerate(rows):
        for k,v in row.items():
            if k in index:
                x[i,index[k]] = v
    return x

def kernel(a,b,n):
    local = a[:,:n]
    ref = b[:,:n]
    dot = local @ ref.T
    total = (local*local).sum(axis=1)[:,None] + (ref*ref).sum(axis=1)[None,:]
    return a[:,n:]@b[:,n:].T + 0.86*dot/np.maximum(total-dot,1.e-10)

def fit(x, y):
    rows = [features(s) for s in x]
    vocab = sorted(set().union(*rows))
    local = [k for k in vocab if k.startswith("local")]
    keys = local+[k for k in vocab if not k.startswith("local")]
    n = len(local)
    a = design(rows,keys)
    g = kernel(a,a,n) + 0.7*np.eye(len(y))
    rhs = np.column_stack((y,np.ones(len(y))))
    coeff = solve(g,rhs,assume_a="pos")
    offset = float(coeff[:,0].sum()/coeff[:,1].sum())
    w = coeff[:,0]-offset*coeff[:,1]

    return (keys,n,a,w,offset),len(w)+1,len(y)

def predict(state, x):
    keys,n,a,w,offset = state
    b = design([features(s) for s in x],keys)
    return kernel(b,a,n)@w+offset
