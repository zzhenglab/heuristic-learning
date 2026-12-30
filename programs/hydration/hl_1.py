import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors as D, rdPartialCharges as PC, AllChem

def features(s):
    m = Chem.MolFromSmiles(s)
    a = list(m.GetAtoms())
    nums = [v.GetAtomicNum() for v in a]
    f = [Crippen.MolLogP(m), Crippen.MolMR(m)*0.08,
         D.CalcTPSA(m)*0.08, D.CalcNumHBD(m), D.CalcNumHBA(m),
         D.CalcNumRotatableBonds(m)*0.4, D.CalcNumAromaticRings(m),
         D.CalcNumAliphaticRings(m), D.CalcFractionCSP3(m)]
    f += [nums.count(i)*0.6 for i in (6,7,8,9,15,16,17,35,53)]
    for pat in ('[OH]','[OH]c','[OH]C=O','O=[#6]','O=[#6]~[#7]',
                '[O]=[S,P]','[N+](=O)[O-]','[NH2]','[NH]','n','[nH]',
                'N#C','[#7X3;!$([#7]~[#6]=O)]','[C;X4;H3]','[C;X4;H0]','C=C',
                '[OH]CC[OH]', '[OH]CCC[OH]', '[OH]C[C;H0]', '[OH]C[O,N]',
                '[CH2;!R]','[cH]','[CH3]c','[c]Cl','[c]Br','[c]F','[CX4](Cl)Cl',
                '[CX4](F)F','[CX2]#[CX2]','[CX2]#[CH]','[S;X2]',
                '[nX2]','[nX3]','[NH2]c',
                '[#7]~[#6](=O)~[#7]','[#7H]~[#6]=O','[NH2]C=O','[C]=[N]'):
        f.append(len(m.GetSubstructMatches(Chem.MolFromSmarts(pat))))
    f += [float(not (7 in nums or 8 in nums)),float(nums.count(6) == len(a)),
          float(any(z in nums for z in (9,17,35,53)))]
    h = Chem.AddHs(m)
    PC.ComputeGasteigerCharges(h)
    q = np.array([v.GetDoubleProp('_GasteigerCharge') for v in h.GetAtoms()])
    q = np.nan_to_num(q,nan=0.0,posinf=0.0,neginf=0.0)
    z = np.array([v.GetAtomicNum() for v in h.GetAtoms()])
    f += [5*q.min(), 5*q.max(),2*np.abs(q).sum(),5*np.sum(q*q)]
    for vals in (q[z==1],q[z==6],-q[z==7],-q[z==8]):
        u = np.maximum(0,vals)
        f += [3*u.sum(), 6*np.sum(u*u), 5*max([0.0]+list(u))]

    mmff = AllChem.MMFFGetMoleculeProperties(h)
    c = np.array([mmff.GetMMFFPartialCharge(i) for i in range(len(z))]) if mmff else q
    f += [2*c.min(), 2*c.max(),np.abs(c).sum(),np.sum(c*c)]
    for vals in (c[z==1],c[z==6],-c[z==7],-c[z==8]):
        u = np.maximum(0,vals)
        f += [1.5*u.sum(), 1.8*np.sum(u*u), 1.6*max([0.0]+list(u))]

    paths = Chem.GetDistanceMatrix(h)
    for r in (1,2,3):
        sums = (paths<=r) @ c
        f += [0.4*np.abs(sums[z!=1]).sum(),0.6*np.max(np.abs(sums))]
    return f, D.GetMorganFingerprint(m, 2).GetNonzeroElements()

def prepare(rows,keys):
    X = np.zeros((len(rows),len(keys)))
    for j,(f,fp) in enumerate(rows):
        for k,c in fp.items():
            if k in keys:
                X[j,keys[k]] = c*0.17
    return np.column_stack((np.array([r[0] for r in rows]),X))

def kernel(A,B,n):

    U,V = A[:,:n],B[:,:n]
    W,Z = A[:,n:],B[:,n:]
    g = U @ V.T
    h = W @ Z.T
    d = (U*U).sum(axis=1)[:,None]+(V*V).sum(axis=1)[None,:]-2*g
    t = h/np.maximum(1e-10,(W*W).sum(axis=1)[:,None]+(Z*Z).sum(axis=1)[None,:]-h)
    return g + 0.6*h + 0.55*t + 0.9*np.exp(-np.maximum(0,d)/24.0)

def fit(x,y):
    rows = [features(s) for s in x]
    keys = {k:i for i,k in enumerate(sorted({k for f,fp in rows for k in fp}))}
    A = prepare(rows,keys)
    n = len(rows[0][0])
    K = kernel(A,A,n)+0.40*np.eye(len(x))
    sol = np.linalg.solve(K,np.column_stack([y,np.ones(len(x))]))
    b = float(sol[:,0].sum()/sol[:,1].sum())
    w = sol[:,0]-sol[:,1]*b

    return (A,n,keys,w,b),len(w)+1,len(x)

def predict(state,x):
    A,n,keys,w,b = state
    if not x:
        return np.zeros(0)
    B = prepare([features(s) for s in x],keys)
    return kernel(B,A,n) @ w+b
