import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, rdMolDescriptors as D

ACIDIC = [(Chem.MolFromSmarts(s),w) for s,w in [
    ('[S](=O)(=O)[NH][c]~[n,o,s]',.67),
    ('[S](=O)(=O)[NH][C](=O)',.95),
    ('[S](=O)(=O)[NH][c]',.21),
    ('[nH]1nnnc1',1.),
    ('[nH]1nncn1',1.),
    ('[NH]([C](=O))[C](=O)',.24),
    ('[OH][c]~[n]',.20),
    ('[OH][c]~[c]([N+](=O)[O-])',.48),
    ('[OH][c]~[c]~[c]~[c]([N+](=O)[O-])',.48)]]
BASIC = [(Chem.MolFromSmarts(s),w) for s,w in [
    ('[CX3](=[NH])[N;X3;!$(NC=O);!$(NS(=O)=O)]',2.6),
    ('[nX2]1c[nX3]cc1',.43),
    ('[nX2]1ccc([N;X3;!$(NC=O)])cc1',1.1),
    ('[nX2]1c([N;X3;!$(NC=O)])cccc1',.42)]]

def ionization(m):
    acid = max([w for pat,w in ACIDIC if m.HasSubstructMatch(pat)]+[0.])
    bases = [w for pat,w in BASIC if m.HasSubstructMatch(pat)]
    for a in m.GetAtoms():
        j = a.GetAtomicNum()
        if j == 8 and (a.GetTotalNumHs() or a.GetFormalCharge() < 0):
            for n in a.GetNeighbors():
                if n.GetAtomicNum() in (6,15,16) and any(
                    b.GetBondTypeAsDouble()==2 and b.GetOtherAtom(n).GetAtomicNum() in (8,16)
                    for b in n.GetBonds()):
                    acid += 1.
        if j != 7 or a.GetIsAromatic():
            continue
        ns = list(a.GetNeighbors())
        if not ns or any(n.GetAtomicNum()!=6 or n.GetHybridization()!=Chem.HybridizationType.SP3 for n in ns):
            continue
        inductive = 0.
        for n in ns:
            for u in n.GetNeighbors():
                if u.GetIdx()==a.GetIdx():
                    continue
                if u.GetAtomicNum()!=6:
                    inductive += 1.5
                elif u.GetIsAromatic():
                    inductive += .8
                else:
                    inductive += .65*sum(v.GetAtomicNum() not in (1,6) for v in u.GetNeighbors())
        strength = {1:2.7,2:3.2,3:2.4,4:3.6}[min(len(ns),4)]
        bases.append(max(.1,strength-inductive))
    return min(1.5,acid), max(bases+[0.])

def features(smiles):
    indptr = [0]
    indices, values = [], []
    x = []
    surfaces = []
    paths, pairs = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            m = Chem.MolFromSmiles('C')
        paths.append(Chem.RDKFingerprint(m,minPath=1,maxPath=6,fpSize=16384,nBitsPerHash=1))
        pairs.append(D.GetHashedAtomPairFingerprintAsBitVect(m,nBits=4096,minLength=1,maxLength=10))
        counts = D.GetHashedMorganFingerprint(m,2,nBits=32768).GetNonzeroElements()
        indices.extend(counts.keys())
        values.extend(counts.values())
        indptr.append(len(indices))
        acid, base = ionization(m)
        p = Crippen.MolLogP(m)
        areas = list(D.SlogP_VSA_(m)) + list(D.PEOE_VSA_(m))
        surfaces.append(areas)
        x.append([(p-3.)/1.8, (D.CalcTPSA(m)-75.)/39.,
                  (m.GetNumHeavyAtoms()-27.)/10., (D.CalcNumHBD(m)-1.)/1.6,
                  (D.CalcNumHBA(m)-5.)/3., (D.CalcNumRotatableBonds(m)-5.)/4.,
                  (D.CalcNumAromaticRings(m)-2.)/1.7, Chem.GetFormalCharge(m),
                  acid*1.6,base*.7,(p-2.4*acid-.81*base-2.)/1.7])
    f = csr_matrix((values,indices,indptr),shape=(len(smiles),32768),dtype=float)
    return (f, np.asarray(x, dtype=float).reshape(-1,11),
            np.asarray(surfaces, dtype=float).reshape(-1,26)/36., paths, pairs)

def kernel(a,b):
    x, y = a[1], b[1]
    k = np.exp(-cdist(x,y,'sqeuclidean')/10.)
    k *= .32
    k += .025 * x.dot(y.T)
    u,v = a[2], b[2]
    k += .024 * u.dot(v.T)
    k += .12 * np.exp(-cdist(u,v,'sqeuclidean')/10.)
    f,g = a[0],b[0]
    k += .002 * (f @ g.T).toarray()
    fb,gb = f.sign(),g.sign()
    shared = (fb @ gb.T).toarray()
    union = np.asarray(fb.sum(axis=1)) + np.asarray(gb.sum(axis=1)).T - shared
    k += .09 * shared/np.maximum(1.,union)
    for i,fp in enumerate(a[3]):
        k[i] += .53*np.asarray(DataStructs.BulkTanimotoSimilarity(fp,b[3]))
        k[i] += .21*np.asarray(DataStructs.BulkTanimotoSimilarity(a[4][i],b[4]))
    return k

def fit(smiles, y):
    z = features(smiles)
    k = kernel(z,z)
    k.flat[::len(y)+1] += .08
    beta = solve(k, np.column_stack([y,np.ones(len(y))]), assume_a='pos')
    b = beta[:,0].sum()/beta[:,1].sum()
    return z, beta[:,0]-b*beta[:,1], float(b)

def predict(state, smiles):
    z,w,b = state
    return np.clip(kernel(features(smiles),z).dot(w)+b,-1.5,4.5)
