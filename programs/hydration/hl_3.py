import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges, Crippen, rdMolDescriptors as rd

groups = (
    "[OX2H][CX4]", "[OX2H]c", "[OX2H][C,S,P]=O", "[OX2H0]([#6])[#6]",
    "[OX1]=[#6]", "[OX1]=[#6][#7]", "[OX1]=[#6][OX2]",
    "[OX1]=[#6][#6]", "[NX3;H2]", "[NX3;H1]", "[NX3;H0]", "[nH]", "[nH0]",
    "[NX1]#C", "[N+](=O)[O-]", "[#7]-c", "[#16]=O", "[#15]=O", "[#16;X2]",
    "[Cl,Br,I,F]c", "[Cl,Br,I,F][CX4]", "[CX4]([F,Cl,Br,I])[F,Cl,Br,I]",
    "[#6]=[#6]", "[#6]#[#6]", "[NX3;H2,H1]c", "[#6;R](=O)[#7;R]"
)
patterns = tuple(Chem.MolFromSmarts(s) for s in groups)

def polarity(m):
    h = Chem.AddHs(m)
    rdPartialCharges.ComputeGasteigerCharges(h)
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in h.GetAtoms()])
    q = np.where(np.isfinite(q), q, 0.)
    z = np.array([a.GetAtomicNum() for a in h.GetAtoms()])
    d = Chem.GetDistanceMatrix(h)
    zz = q[:,None]*q[None,:]
    values = [6*np.sum(q*q), 3*np.abs(q).sum(), 6*q.max(), 6*q.min(),
              12*np.sum(zz/(1+d)), 6*np.sum(zz/(1+d*d)), 3*np.sum(np.abs(zz)/(1+d*d))]
    for t in [1,6,7,8,9,17]:
        qs = q[z==t]
        values.extend([4*qs.sum(),8*np.dot(qs,qs)])
    return values

def sites(m):
    total = 0.0
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        hs = a.GetTotalNumHs()
        if z == 8:
            if hs:
                total += 2.6
            elif a.GetDegree() == 1:
                c = a.GetNeighbors()[0]
                zs = [b.GetAtomicNum() for b in c.GetNeighbors() if b.GetIdx()!=a.GetIdx()]
                if c.GetAtomicNum()==6:
                    if 7 in zs:
                        total += 4.5 if c.GetIsAromatic() else 3.4
                    elif 8 in zs:
                        total += 1.7
                    else:
                        total += 2.2
                elif c.GetAtomicNum() == 7:
                    total += 0.9
                else:
                    total += 2.5
            else:
                acyl = any(b.GetAtomicNum()==6 and any(t.GetBondTypeAsDouble()==2 and
                           t.GetOtherAtom(b).GetAtomicNum()==8 for t in b.GetBonds()) for b in a.GetNeighbors())
                total += 0.2 if acyl else 1.5
        if z == 7 and not a.GetFormalCharge():
            acyl = any(b.GetAtomicNum()==6 and any(t.GetBondTypeAsDouble()==2 and
                       t.GetOtherAtom(b).GetAtomicNum()==8 for t in b.GetBonds()) for b in a.GetNeighbors())
            if acyl or (a.GetIsAromatic() and a.GetDegree()+hs==3):
                total += 0.6*hs
            elif a.GetIsAromatic() or a.GetDegree()==1 and hs==0:
                total += 1.9
            else:
                total += 1.55 + 0.35*hs
    return total

def resonance(m):

    dist = Chem.GetDistanceMatrix(m)
    total = 0.
    for a in m.GetAtoms():
        if a.GetAtomicNum() not in (7,8,16) or a.GetIsAromatic():
            continue
        for b in a.GetBonds():
            c = b.GetOtherAtom(a)
            if b.GetBondTypeAsDouble()!=2 or not c.GetIsAromatic():
                continue
            donors = [t for t in m.GetAtoms() if t.GetIsAromatic() and
                      ((t.GetAtomicNum()==7 and t.GetDegree()+t.GetTotalNumHs()==3) or
                       t.GetAtomicNum() in (8,16)) and
                      dist[c.GetIdx(),t.GetIdx()] in (1.,3.)]
            if not donors:
                continue
            donor = min(donors, key=lambda t: (dist[a.GetIdx(),t.GetIdx()], t.GetAtomicNum()))
            r = dist[a.GetIdx(),donor.GetIdx()]*1.35
            rivals = sum(t.GetAtomicNum() in (7,8,16) and not t.GetIsAromatic()
                          and dist[donor.GetIdx(),t.GetIdx()] in (2.,4.)
                          and any(v.GetBondTypeAsDouble()==2 and v.GetOtherAtom(t).GetIsAromatic()
                                  for v in t.GetBonds()) for t in m.GetAtoms())
            q = {8:0.26,7:0.19,16:0.16}[a.GetAtomicNum()]
            q *= (1.0 if donor.GetAtomicNum()==7 else 0.5)/max(1,rivals)
            total -= 166*(1.-1./78.)*q*q*(1./1.8+1./2.0-2./r)
    return total

def overlap(m):
    hydroxyls = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==8
                 and a.GetTotalNumHs() and a.GetDegree()==1]
    d = Chem.GetDistanceMatrix(m)

    return 0.66*sum(0.55**max(0,d[i,j]-3) for i in hydroxyls for j in hydroxyls if i<j)

def features(s):
    m = Chem.MolFromSmiles(s)
    x = [1.35*Crippen.MolLogP(m), 0.06*Crippen.MolMR(m),
         0.02*rd.CalcLabuteASA(m), 0.08*rd.CalcTPSA(m),
         1.6*rd.CalcNumHBD(m), 1.3*rd.CalcNumHBA(m), 0.25*rd.CalcNumRotatableBonds(m),
         0.55*rd.CalcNumAromaticRings(m), 0.5*rd.CalcNumAliphaticRings(m)]
    x += [1.2*len(m.GetSubstructMatches(p)) for p in patterns]
    atoms = [a.GetAtomicNum() for a in m.GetAtoms()]
    x += [w*atoms.count(z) for z,w in [(6,0.27),(7,1.2),(8,1.1),(9,0.45),(15,1.4),(16,1.1),(17,0.45),(35,0.55),(53,0.8)]]
    x += polarity(m)
    x = [0.65*v for v in x]
    fp = rd.GetMorganFingerprint(m,2).GetNonzeroElements()
    return x, fp, -2.3*sites(m) + resonance(m) + overlap(m)

def encode(x, vocab=None):
    vals = [features(s) for s in x]
    if vocab is None:
        vocab = sorted(set(k for row,fp,prior in vals for k in fp))
    ids = {k:i for i,k in enumerate(vocab)}
    f = np.zeros((len(x),len(vocab)))
    for i,(row,fp,prior) in enumerate(vals):
        for k,v in fp.items():
            if k in ids:
                f[i,ids[k]] = np.sqrt(v)
    return np.array([row for row,fp,prior in vals]), f, vocab, np.array([prior for row,fp,prior in vals])

def kernel(a,b,f,g):
    dot = f @ g.T
    sim = dot / np.maximum(np.sum(f*f,1)[:,None]+np.sum(g*g,1)[None,:]-dot,1.0)
    return a @ b.T + 1.25*sim

def fit(x,y):
    a,f,keys,prior = encode(x)
    k = kernel(a,a,f,f) + 0.28*np.eye(len(x))
    sol = np.linalg.solve(k,np.column_stack((y-prior,np.ones(len(x)))))
    offset = sol[:,0].sum()/sol[:,1].sum()
    alpha = sol[:,0]-offset*sol[:,1]
    return (a,f,keys,alpha,offset), len(x)+1, len(x)

def predict(state,x):
    a,f,keys,alpha,offset = state
    b,g,_,prior = encode(x,keys)
    return prior + kernel(b,a,g,f) @ alpha + offset
