import numpy as np
from scipy import sparse, linalg
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

BASIC = Chem.MolFromSmarts('[N;X3;v3;+0;!$(N-[C,S,P]=[O,N,S]);!$(N-[a]);!$(N-[N,O])]')
ACID = Chem.MolFromSmarts('[OH1,O-]-[C,S,P](=O)')

AMIDINE = Chem.MolFromSmarts('[CX3](=[NX2;!$(N-O)])-[NX3]')
HETERO_N = Chem.MolFromSmarts('[nH0;+0]')
SULF = Chem.MolFromSmarts('S(=O)(=O)[N;!H0]')
PHENOL = Chem.MolFromSmarts('[OH]-c')

def ionization(m):
    nb = [m.GetAtomWithIdx(t[0]).GetTotalNumHs() for t in m.GetSubstructMatches(BASIC)]
    primary = nb.count(2)
    secondary = nb.count(1)
    tertiary = nb.count(0)
    acid = len(m.GetSubstructMatches(ACID))
    amidine = len(m.GetSubstructMatches(AMIDINE))
    sulfonamide = len(m.GetSubstructMatches(SULF))
    phenol = len(m.GetSubstructMatches(PHENOL))
    aromatic_n = len(m.GetSubstructMatches(HETERO_N))
    strength = 1.95*primary + 1.8*secondary + 1.15*tertiary + 2.1*amidine
    penalty = min(strength,2.6)+1.9*acid+0.28*sulfonamide
    return [penalty/1.4,primary,secondary,tertiary,acid,amidine,
            sulfonamide*0.65,phenol*0.5,aromatic_n/2.]

def electrostatic(m):

    distances = Chem.GetDistanceMatrix(m)
    atoms = list(m.GetAtoms())
    n_ids = [t[0] for t in m.GetSubstructMatches(BASIC)]
    hetero = [a.GetIdx() for a in atoms if a.GetAtomicNum() in (7,8,9,16,17)]
    arom = [a.GetIdx() for a in atoms if a.GetIsAromatic()]
    effects = []
    for i in n_ids:
        effect = sum({1:2.,2:1.25,3:0.54,4:0.21}.get(distances[i,j],0.) for j in hetero)
        if any(distances[i,j]==2 for j in arom):
            effect += 0.67
        if atoms[i].GetTotalNumHs()==0:
            effect += 0.45
        effects.append(max(0.,2.5-effect))
    hbond = [i for i in hetero if atoms[i].GetAtomicNum() in (7,8)]
    donor = [i for i in hbond if atoms[i].GetTotalNumHs() > 0]
    close = sum(any(distances[i,j] in (4,5) for j in hbond) for i in donor)
    exposed = sum(1. for a in atoms if a.GetAtomicNum()==6 and a.GetTotalNumHs() and
                  all(distances[a.GetIdx(),j] >= 3 for j in hetero))
    hydro_area = rd.CalcLabuteASA(m) - rd.CalcTPSA(m)
    solvent = hydro_area / 38. - max(effects,default=0.) - 2.3*len(m.GetSubstructMatches(ACID))
    return [max(effects,default=0.),sum(effects)/2.,close/2.,exposed/6.,hydro_area/40.,solvent/1.3]

def polar_sites(m):

    atoms = list(m.GetAtoms())
    dist = Chem.GetDistanceMatrix(m)
    acceptors = [a.GetIdx() for a in atoms if
                 (a.GetAtomicNum()==8 and a.GetTotalNumHs()==0) or
                 (a.GetAtomicNum()==7 and a.GetIsAromatic() and not a.GetTotalNumHs())]
    donors = [a.GetIdx() for a in atoms if a.GetAtomicNum() in (7,8) and a.GetTotalNumHs()]
    hydroxy = sum(atoms[i].GetAtomicNum()==8 for i in donors)
    aryl_amines = sum(any(n.GetIsAromatic() for n in atoms[i].GetNeighbors()) and
                      atoms[i].GetAtomicNum()==7 for i in donors)
    pairable = sum(any(3 <= dist[i,j] <= 4 for j in acceptors) for i in donors)
    hetero = [a.GetIdx() for a in atoms if a.GetAtomicNum() in (7,8)]
    isolated = sum(all(i==j or dist[i,j]>3 for j in hetero) for i in hetero)
    aryl_polar = sum(atoms[i].GetIsAromatic() for i in hetero)
    cluster = sum(1. for i in hetero for j in hetero if i < j and dist[i,j]<=3)
    polar = rd.CalcTPSA(m)-7.5*aryl_amines-6.*pairable-3.*aryl_polar
    return [hydroxy, aryl_amines/1.5, pairable/1.5, isolated/2., aryl_polar/2., cluster/5., polar/32.]

def descriptors(m):
    atoms = m.GetAtoms()
    charges = [a.GetFormalCharge() for a in atoms]
    hydro = sum({6:0.38,7:-0.67,8:-0.72,9:0.18,16:0.15,17:0.65,35:0.84,53:1.0}.get(a.GetAtomicNum(),0.) for a in atoms)
    ions = ionization(m)
    return [hydro, m.GetNumHeavyAtoms()/9.,
            sum(a.GetAtomicNum()==6 for a in atoms)/7.,
            sum(a.GetIsAromatic() for a in atoms)/6.,
            sum(a.GetAtomicNum() in (17,35,53) for a in atoms)/1.5,
            rd.CalcTPSA(m)/35., rd.CalcNumHBA(m)/3.,
            rd.CalcNumHBD(m)/1.5,rd.CalcNumRotatableBonds(m)/4.,
            rd.CalcNumRings(m)/2.,rd.CalcFractionCSP3(m)/0.35,
            sum(charges),sum(abs(c) for c in charges)/2.] + ions + electrostatic(m) + polar_sites(m)

def features(smiles):
    desc = []
    local_ids = []
    multiplicity = []
    local_ptr = [0]
    indices = []
    values = []
    ptr = [0]
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        desc.append(descriptors(mol))
        paths = Chem.UnfoldedRDKFingerprintCountBased(mol, minPath=1, maxPath=5, branchedPaths=False)
        counts = paths.GetNonzeroElements()
        local_ids.extend([bit % 65536 for bit in counts])
        multiplicity.extend([n**0.5 for n in counts.values()])
        local_ptr.append(len(multiplicity))
        fp = rd.GetHashedMorganFingerprint(mol, 2, nBits=16384)
        for bit, count in fp.GetNonzeroElements().items():
            indices.append(bit)
            values.append(np.sqrt(count))
        ptr.append(len(values))
    x = sparse.csr_matrix((values, indices, ptr), shape=(len(smiles),16384),dtype=np.float64)

    local = sparse.csr_matrix((multiplicity, local_ids, local_ptr), shape=(len(smiles),65536),dtype=np.float64)
    local.sum_duplicates()
    return x, local, np.array(desc, dtype=np.float64).reshape(len(smiles), 35)

def tanimoto(x, z):
    g = (x @ z.T).toarray()
    nx = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    nz = np.asarray(z.multiply(z).sum(axis=1)).ravel()
    return g / np.maximum(nx[:,None] + nz[None,:] - g, 1e-9)

def partition_profile(d):
    acid = np.minimum(d[:,17], 1.)
    basic = d[:,22] + 1.7*d[:,18]

    return np.column_stack([2.4*acid, basic, d[:,11], d[:,0]/1.8,
                            d[:,27], d[:,34]/2., d[:,25]/2.])

def kernel(f1, f2):
    x, local, d = f1
    z, other, e = f2
    from scipy.spatial.distance import cdist
    r = np.exp(-cdist(d,e,metric='sqeuclidean')/24.)
    k = 0.85*r + 0.025*(d @ e.T) + 0.6*tanimoto(x,z)
    del r
    profile = np.exp(-cdist(partition_profile(d),partition_profile(e),metric='sqeuclidean')/6.)
    k += 0.36*profile
    k += (1.55+0.34*profile)*tanimoto(local,other)
    return k

def fit(smiles, y):
    x = features(smiles)
    k = kernel(x, x)
    k.flat[::len(y)+1] += 0.23
    mean = float(np.mean(y))
    a = linalg.solve(k, y-mean, assume_a='pos', overwrite_a=True)
    return (x, a, mean)

def predict(state, smiles):
    x, a, mean = state
    return np.clip(kernel(features(smiles), x).dot(a) + mean,-1.5,4.5)
