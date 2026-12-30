import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors as D

AMINE = Chem.MolFromSmarts('[N;X3;+0;!$(N~a);!$(N-[N,O,S,P]);!$(N-C=,#[C,N,O,S])]')
ACID = Chem.MolFromSmarts('[O;H1,-1]-[C,P,S](=[O,S])')
AMIDINE = Chem.MolFromSmarts('[C;X3](=[N;X2,X3])-[N;X3]')
QUAT = Chem.MolFromSmarts('[N+;X4]')

POLAR = tuple(Chem.MolFromSmarts(p) for p in [
    '[n;+0;H0;r6]',
    '[n;+0;H0;r5]~[c;r5]~[n;r5]',
    '[n;r6]~[c;r6]-[N;X3;!$(N-C=O)]',
    '[n;r6]~[c;r6]~[c;r6]~[c;r6]-[N;X3;!$(N-C=O)]',
    '[S](=O)(=O)-[N;H1,H2]',
    '[c]-[O;H1]',
    '[n;r5]~[n;r5]~[n;r5]~[n;r5]',
    '[C,S](=O)-[N;H1]-[C,S](=O)',
    '[C;X4]-[C](=O)-[OH,O-]',
    'c-[C](=O)-[OH,O-]',
    '[OH,O-]-C(=O)-[C;X4]-[F,Cl,O,S,N]',
    '[OH,O-]-C(=O)-[C;X4]-[C;X4]-[F,Cl,O,S,N]',
    '[N;X3;!$(N-C=O)]-[C;X4]-a',
    '[N;X3;!$(N-C=O)]-[C;X4]-[C;X4]-[O,N]',
    '[N;X3;R;!$(N-C=O)]1CCOCC1',
    '[N;X3;R;!$(N-C=O)]1CCNCC1',
    '[n;r6]~[c;r6]~[n;r6]',
    '[n;r6]~[n;r6]',
    '[nH;r5]~[n;r5]',
    '[N,O;H1,H2]-c:c-[C,S]=O',
])
def polar_groups(m):
    return [float(m.HasSubstructMatch(p)) for p in POLAR]

def basicity(m, ns):

    score = []
    for (i,) in ns:
        a = m.GetAtomWithIdx(i)
        b = (2.55, 3.4, 3.1)[min(a.GetTotalNumHs(), 2)]
        for c in a.GetNeighbors():
            for d in c.GetNeighbors():
                if d.GetIdx() == i:
                    continue
                if d.GetAtomicNum() != 6:
                    b -= 1.75
                elif d.GetIsAromatic():
                    b -= 0.9
                else:
                    for e in d.GetNeighbors():
                        if e.GetIdx() != c.GetIdx() and e.GetAtomicNum() != 6:
                            b -= 0.72
        score.append(max(0,b))
    return [max([0.0] + score), sum(score)]

def ionization(m):
    ns = m.GetSubstructMatches(AMINE)
    counts = [0,0,0]
    for (i,) in ns:
        a = m.GetAtomWithIdx(i)
        counts[min(2,a.GetTotalNumHs())] += 1
    acids = len(m.GetSubstructMatches(ACID))
    bases = len(ns) + len(m.GetSubstructMatches(QUAT)) + len(set(k[0] for k in m.GetSubstructMatches(AMIDINE)))
    return counts + [acids,bases,min(1,acids),min(1,bases)] + basicity(m,ns)

def features(smiles):
    rowptr, ids, values = [0], [], []
    desc = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        fp = D.GetHashedMorganFingerprint(m, 2, nBits=262144)
        for k, v in fp.GetNonzeroElements().items():
            ids.append(k)
            values.append(v**0.5)
        ff = D.GetHashedMorganFingerprint(m, 3, nBits=65536, useFeatures=True)
        for k,v in ff.GetNonzeroElements().items():

            ids.append(k+262144)
            values.append(0.64*v**0.4)
        rowptr.append(len(values))
        lp, mr = Crippen.MolLogP(m), Crippen.MolMR(m)
        desc.append([lp, mr, D.CalcTPSA(m), D.CalcNumHeavyAtoms(m),
                     D.CalcNumHBA(m), D.CalcNumHBD(m), D.CalcNumRotatableBonds(m),
                     D.CalcNumAromaticRings(m), D.CalcNumAliphaticRings(m),
                     D.CalcFractionCSP3(m), Chem.GetFormalCharge(m)] + ionization(m) + polar_groups(m))
    x = csr_matrix((values,ids,rowptr), shape=(len(smiles),327680),dtype=float)
    return x, np.asarray(desc, dtype=float).reshape((-1, 40))

def kernel(a,b):
    x,p = a
    y,q = b
    xy = (x @ y.T).toarray()
    denom = x.multiply(x).sum(axis=1).A + y.multiply(y).sum(axis=1).A.T - xy
    k = 0.20 * xy / np.maximum(denom, 1.0) + xy / 112.0
    pq = p @ q.T
    k += 0.055 * pq
    d = np.sum(p*p,axis=1)[:,None] + np.sum(q*q,axis=1)[None,:] - 2*pq
    k += 0.66 * np.exp(-0.023 * np.maximum(0, d))
    return k

def fit(smiles, y):
    x,p = features(smiles)
    mu, scale = p.mean(axis=0), np.maximum(p.std(axis=0), 0.1)
    scale[20:] = np.maximum(scale[20:]*1.7, 0.45)
    f = (x, (p - mu)/scale)
    k = kernel(f,f)
    k.flat[::len(y)+1] += 0.13
    base = float(y.mean())
    w = solve(k,y-base,assume_a='pos',overwrite_a=True)
    return f, mu, scale, base, w

def predict(state, smiles):
    f, mu, scale, base, w = state
    x,p = features(smiles)
    z = base + kernel((x,(p-mu)/scale), f) @ w
    return np.clip(z, -1.5, 4.5)
