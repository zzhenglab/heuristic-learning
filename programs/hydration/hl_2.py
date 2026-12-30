import numpy as np
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import Crippen, rdPartialCharges

def is_carbonyl(a):
    return a.GetAtomicNum()==6 and any(b.GetBondTypeAsDouble()==2 and b.GetOtherAtom(a).GetAtomicNum()==8 for b in a.GetBonds())

def reference(m):

    energy = 1.65 + 0.15*m.GetNumHeavyAtoms() - 2.35*rd.CalcNumAromaticRings(m)
    for b in m.GetBonds():
        if b.GetBeginAtom().GetAtomicNum()==6 and b.GetEndAtom().GetAtomicNum()==6:
            if b.GetBondTypeAsDouble()==2:
                energy -= 0.9
            elif b.GetBondTypeAsDouble()==3:
                energy -= 1.7
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        if z==6:
            continue
        h = a.GetTotalNumHs()
        ns = list(a.GetNeighbors())
        acyl = any(is_carbonyl(t) for t in ns)
        if z==8:
            if any(t.GetFormalCharge()>0 and t.GetAtomicNum()==7 for t in ns):
                energy -= 2.35
            elif h:
                energy -= 3.6 if acyl else 6.9
            elif a.GetDegree()==1:
                energy -= 5.35
            elif acyl:
                energy -= 0.6
            else:
                energy -= 2.3 if a.GetIsAromatic() else 3.6
        elif z==7 and a.GetFormalCharge()==0:
            if acyl:
                energy -= 1.5 + 1.15*h
            elif a.GetIsAromatic():
                energy -= 4.1 if h or a.GetDegree()==2 else 1.8
            else:
                energy -= 6.0 if h else 5.0
                if any(t.GetIsAromatic() for t in ns):
                    energy += 1.25
        elif z in (9,17,35,53):
            energy -= {9:0.95,17:1.2,35:1.5,53:1.7}[z]
            energy += 0.32*sum(t.GetAtomicNum() in (9,17,35,53) for n in ns for t in n.GetNeighbors() if t.GetIdx()!=a.GetIdx())
        elif z==16:
            energy -= 2.8

    for ring in m.GetRingInfo().AtomRings():
        ns = [m.GetAtomWithIdx(i) for i in ring]
        count = sum(a.GetAtomicNum()==7 and a.GetIsAromatic() and a.GetTotalDegree()==2 for a in ns)
        energy += 2.6*max(0,count-1)
    return energy

def conjugation(m):

    e = 0.0
    for ring in m.GetRingInfo().AtomRings():
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        if not all(a.GetIsAromatic() for a in atoms):
            continue
        acceptors = 0
        donors = 0
        for a in atoms:
            if a.GetAtomicNum()==7 and a.GetTotalDegree()==3:
                donors += 1
            for b in a.GetBonds():
                n = b.GetOtherAtom(a)
                if n.GetIdx() in ring:
                    continue
                if b.GetBondTypeAsDouble()==2 and n.GetAtomicNum() in (7,8,16):
                    acceptors += 1
                if n.GetAtomicNum()==7 and n.GetTotalDegree()==3 and b.GetIsConjugated():
                    donors += 1

        imines = sum(a.GetAtomicNum()==7 and a.GetTotalDegree()==2 for a in atoms)
        if acceptors and donors:
            e -= 2.5*min(acceptors,donors)**0.5 + 1.3*(donors-1)**0.5
        if imines and donors:
            e -= 1.45*(donors*imines)**0.5/(1.0+0.5*(imines-1))
    return e

def crowding(m):

    oh = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==8 and a.GetTotalNumHs()==1
          and any(n.GetHybridization()==Chem.HybridizationType.SP3 and n.GetAtomicNum()==6 for n in a.GetNeighbors())]

    offset = reference(m) + conjugation(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum()!=6 or not any(b.GetAtomicNum()==7 for b in a.GetNeighbors()):
            continue
        if any(b.GetBondTypeAsDouble()==2 and b.GetOtherAtom(a).GetAtomicNum()==8 for b in a.GetBonds()):
            offset -= 2.4 + 1.6 * a.GetIsAromatic()
    if len(oh)<2:
        return offset
    d = Chem.GetDistanceMatrix(m)
    return offset + sum(0.85 * (0.25 ** max(0.0,d[i,j]-3.0)) for i in oh for j in oh if i<j)

def polarity(m,f):
    mh = Chem.AddHs(m)
    rdPartialCharges.ComputeGasteigerCharges(mh)
    q = np.array([a.GetDoubleProp('_GasteigerCharge') for a in mh.GetAtoms()])
    q = np.where(np.isfinite(q),q,0.0)
    f['charge_high'] = q.max()*4.0
    f['charge_low'] = q.min()*4.0
    f['charge_moment'] = (q @ q)*3.0
    f['charge_abs'] = np.abs(q).sum()*0.75
    for a in mh.GetAtoms():
        z = a.GetAtomicNum()
        u = q[a.GetIdx()]
        f['partial'+str(z)] += 2.5*u
        f['squared'+str(z)] += 7.0*u*u

    radii = np.array([{1:1.12,6:1.8,7:1.6,8:1.45,9:1.47,16:1.8,17:1.78}.get(a.GetAtomicNum(),1.9) for a in mh.GetAtoms()])
    d = Chem.GetDistanceMatrix(mh)
    rr = radii[:,None]*radii[None,:]
    dist2 = 1.75*d**1.5
    kernel = 1.0/np.sqrt(dist2+rr*np.exp(-0.25*dist2/rr))
    f['born'] = float(35.0*q @ kernel @ q)

def site_features(m,f):
    d = Chem.GetDistanceMatrix(m)
    ac = []
    dn = []
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        i = a.GetIdx()
        if z not in (7,8):
            continue
        h = a.GetTotalNumHs()
        if h:
            dn.append(i)
            f['donor'+str(z)] += 1.0
            f['donor_h'] += 0.8*h
        if z==8 or (a.GetFormalCharge()==0 and not any(is_carbonyl(n) for n in a.GetNeighbors())
                and not (a.GetIsAromatic() and a.GetTotalDegree()==3)):
            ac.append(i)
        for step in (2,3):
            contacts = sum(d[i]==step)
            f['near'+str((step,z,h>0))] += 0.23*contacts
            f['shield'+str(z)] += 0.12*max(0,contacts-2)**1.5
    for i in dn:
        for j in ac:
            if 2 <= d[i,j] <= 6:
                f['pair'+str(int(d[i,j]))] += 0.48
                if d[i,j] in (3,4):
                    f['hbcontact'] += 0.58
    f['donor_present'] = 0.8*float(len(dn)>0)
    f['acceptor_present'] = 0.65*float(len(ac)>0)
    f['excess_hba'] = 0.6*max(len(ac)-len(dn),0)

def features(m):
    f = defaultdict(float)
    polarity(m,f)
    if all(a.GetAtomicNum()!=8 for a in m.GetAtoms()):
        site_features(m,f)
    f['bias'] = 15.0
    f['logp'] = Crippen.MolLogP(m)
    f['mr'] = Crippen.MolMR(m) * 0.07
    f['psa'] = rd.CalcTPSA(m) * 0.07
    f['hbd'] = rd.CalcNumHBD(m) * 1.8
    f['hba'] = rd.CalcNumHBA(m) * 1.4
    f['rot'] = rd.CalcNumRotatableBonds(m) * 0.55
    f['ring'] = rd.CalcNumRings(m)
    f['ar'] = rd.CalcNumAromaticRings(m)
    nums = [a.GetAtomicNum() for a in m.GetAtoms()]
    nitrogen = nums.count(7)
    oxygen = nums.count(8)
    f['polarclass'+str((nitrogen>0,oxygen>0))] = 2.0
    f['pureHC'] = 1.0 * all(z==6 for z in nums)
    nx = sum(z in (9,17,35,53) for z in nums)
    f['halo'] = float(nx>0)
    f['multiplehalogens'] = min(nx,2)*0.65
    f['heterocycle'] = rd.CalcNumHeterocycles(m)
    f['arhet'] = rd.CalcNumAromaticHeterocycles(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum()==6:
            around = [b.GetAtomicNum() for b in a.GetNeighbors()]
            f['geminal'] += 0.7 * max(0,sum(z in (9,17,35,53) for z in around)-1)
            if a.GetHybridization()==Chem.HybridizationType.SP2 and 8 in around:
                carbonyl = any(b.GetBondTypeAsDouble()==2 and b.GetOtherAtom(a).GetAtomicNum()==8 for b in a.GetBonds())
                if carbonyl:
                    f['CO'] += 1.2
                    f['ester'] += 1.2 * (around.count(8)>1)
                    f['amide'] += 2.0 * (7 in around)
                    f['conjCO'] += 0.4 * a.GetIsAromatic()
        s = a.GetSymbol()
        f['atom'+s] += 0.45 if s == 'C' else 1.0
        f['shell'+s+str((str(a.GetHybridization()),a.GetTotalNumHs(),a.GetIsAromatic()))] += 0.35 if s == 'C' else 1.2
    for b in m.GetBonds():
        ends = sorted([b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()])
        f['bond'+str(ends)+str(b.GetBondType())] += 0.35 if ends == ['C','C'] else 0.8
    info = {}
    fp = rd.GetMorganFingerprint(m,2,bitInfo=info)
    for key,num in fp.GetNonzeroElements().items():
        idx,r = info[key][0]
        scale = (0.36,0.31,0.18) if m.GetAtomWithIdx(idx).GetSymbol() == 'C' else (1.0,0.8,0.38)
        f['fp'+str(key)] = num*scale[r]
    if all(z in (6,9,17,35,53) for z in nums):
        for k in ('atomC','rot','ar','ring','halo','geminal','multiplehalogens','logp','charge_abs','born'):
            f['weak'+k] = 0.6*f[k]
    return f

def fit(x,y):
    mols = [Chem.MolFromSmiles(sm) for sm in x]
    y = y - np.array([crowding(m) for m in mols])
    data = [features(m) for m in mols]
    names = sorted(set().union(*data))
    X = np.array([[row.get(k,0.0) for k in names] for row in data])

    var = np.array([0.25 if all(a.GetAtomicNum() in (6,9,17,35,53) for a in m.GetAtoms()) else 0.4 for m in mols])
    alpha = np.linalg.solve(X @ X.T + np.diag(var), y)
    weights = X.T @ alpha
    return dict(zip(names,weights.tolist())), len(names), 0

def predict(state,x):
    mols = [Chem.MolFromSmiles(sm) for sm in x]
    return np.array([crowding(m)+sum(state.get(k,0.0)*v for k,v in features(m).items()) for m in mols],dtype=float)
