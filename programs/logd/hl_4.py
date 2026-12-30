import numpy as np
from scipy import sparse, linalg
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D, Crippen

PATTERNS = [
    '[N;X3;+0;!$(N-[!#6]);!$(N-[c]);!$(N-[C,S,P]=[O,S,N]);!$(N-C#N)]',
    '[N;X3;H2;+0;!$(N-[!#6]);!$(N-c);!$(N-C=[O,S,N])]',
    '[N;X3;H1;+0;!$(N-[!#6]);!$(N-c);!$(N-C=[O,S,N])]',
    '[N;X3;H0;+0;!$(N-[!#6]);!$(N-c);!$(N-C=[O,S,N])]',
    '[N;X3;!$(N-C=[O,S,N])]-[c]',
    '[N;X3]-[C;X3](=[N])',
    '[n;H0;+0]',
    '[N;+1;!$(N-[O-])]',
    '[C;X3](=O)[O;H1,-1]',
    '[P,S](=O)[O;H1,-1]',
    '[c]1[n][n][n][n]1',
    '[N;H1,H2]-S(=O)(=O)',
    '[O;H1]-[c]',
    '[O;-1;!$(O-[N+])]',
    'n1ccc([N;X3;!$(N-C=O)])cc1',
    'n1c([N;X3;!$(N-C=O)])cccc1',
    '[nH,n;X3]1cncc1',
    '[nH,n;X3]1c([N;X3])ncc1',
    '[N;X3]([S](=O)(=O))-[C;X3]=[O,S]',
    '[N;H1]([S](=O)(=O))-[c]:[n]',
    '[N;H1]([C;X3]=[O,S])-[C;X3]=[O,S]',
]
QUERIES = tuple(Chem.MolFromSmarts(p) for p in PATTERNS)

def basic_environment(m):

    v = np.zeros(14)
    for idx, in m.GetSubstructMatches(QUERIES[0]):
        atom = m.GetAtomWithIdx(idx)
        h = min(2,atom.GetTotalNumHs())
        d = 0.0
        seen = {idx}
        near = [atom]
        for hop in range(1,5):
            nxt = [b for a in near for b in a.GetNeighbors() if b.GetIdx() not in seen]
            seen.update(b.GetIdx() for b in nxt)
            for b in nxt:
                if b.GetAtomicNum()!=6:
                    d += [0,2,1.0,.35][hop-1]
                elif b.GetHybridization()!=Chem.HybridizationType.SP3:
                    d += [2,.75,.18,.03][hop-1]
            near = nxt
        strength = np.array([1,d<.45,d<1,d<2])
        v[4*h:4*h+4] += .5*strength
        v[12] = max(v[12],max(.0,2.7+.55*(h>0)-d)*.45)
        v[13] += .35*int(atom.IsInRing())
    return v

def ionization(m):
    counts = np.array([len(m.GetSubstructMatches(q)) for q in QUERIES])
    presence = np.minimum(counts,1)
    return np.r_[presence*.55, np.maximum(counts-1,0)*.2,basic_environment(m)]

def features(smiles):
    rows, columns, values = [], [], []
    x = np.empty((len(smiles), 8 + 2*len(QUERIES) + 14 + 40))
    for i,s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            m = Chem.MolFromSmiles('C')

        local = D.GetHashedMorganFingerprint(m, 1, nBits=65536).GetNonzeroElements()
        for k,v in D.GetHashedMorganFingerprint(m, 2, nBits=65536).GetNonzeroElements().items():
            rows.append(i)
            columns.append(k)
            values.append((.64*v+.54*local.get(k,0))**.5)

        single = D.GetHashedMorganFingerprint(m, 0, nBits=32768, useFeatures=True).GetNonzeroElements()
        fp = D.GetHashedMorganFingerprint(m, 2, nBits=32768, useFeatures=True)
        for k,v in fp.GetNonzeroElements().items():
            rows.append(i)
            columns.append(65536+k)
            values.append(.72*((v-.8*single.get(k,0))**.5))
        x[i,8:-40] = ionization(m)

        x[i,-40:-4] = .005*np.asarray(list(D.SlogP_VSA_(m))+
                                       list(D.SMR_VSA_(m))+
                                       list(D.PEOE_VSA_(m)))
        x[i,-4:] = [.012*(Crippen.MolMR(m)-100.), .45*D.CalcFractionCSP3(m),
                    .1*D.CalcNumAliphaticRings(m),.1*D.CalcNumAmideBonds(m)]
        lp = Crippen.MolLogP(m)
        lp -= .8*max(0., lp-5.6)
        x[i,:8] = [1., (lp-3.)*.5, (D.CalcTPSA(m)-75.)*.01,
                (m.GetNumHeavyAtoms()-27.)*.04, D.CalcNumHBD(m)*.2,
                D.CalcNumHBA(m)*.1, D.CalcNumRotatableBonds(m)*.07, D.CalcNumAromaticRings(m)*.15]
    return sparse.csr_matrix((values,(rows,columns)), shape=(len(smiles),98304)), x

def coupled(x):

    base = np.tanh((x[:,1:8]-np.array([0.,0.,0.,.26,.46,.31,.36]))*
                   np.array([1.,1.8,2.2,1.5,2.,1.5,1.5]))
    ni = len(QUERIES)
    ion = x[:,8:8+ni]
    strength = x[:,8+2*ni+12]
    charge = np.column_stack((ion[:,0],ion[:,5],ion[:,8],ion[:,10],strength))
    return base,charge

def kernel(U, V):
    a,x = U
    b,y = V
    dot = (a @ b.T).toarray()
    ab = np.asarray(a.multiply(a).sum(axis=1))
    bb = np.asarray(b.multiply(b).sum(axis=1))

    K = dot / (ab + bb.T - dot + 1e-12)
    K *= .76
    K += .004*dot
    K += x @ y.T
    u,v = coupled(x)
    w,z = coupled(y)
    interaction = u @ w.T
    interaction *= .04*interaction + .12*(v @ z.T)
    K += interaction
    return K

def fit(smiles, y):
    train = features(smiles)
    K = kernel(train, train)
    K.flat[::len(y)+1] += .15
    alpha = linalg.solve(K,y-2.2,assume_a='pos',overwrite_a=True)
    return train, alpha

def predict(state, smiles):
    train, alpha = state
    return np.clip(2.2+kernel(features(smiles),train) @ alpha,-1.5,4.5)
