import math
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem.EState.EState import EStateIndices

_PATTERNS = (
    "[CX3](=[OX1])[OX2H1,OX1-]",
    "[S,P](=O)[OX2H1,OX1-]",
    "S(=O)(=O)[NH]C(=O)",
    "[CX3](=[NH,NH2+,NX2])[N;!$(N-C=O)]",
    "[N;X3]-[c]",
    "[nH]",
    "[nH0;+0]",
    "[OX2H]-[c]",
    "[OX2H]-[CX4]",
    "[CX3](=[OX1])[NX3]",
    "[CX3](=[OX1])[OX2][#6]",
    "[CX3](=[OX1])",
    "[SX4](=O)(=O)[NX3]",
    "[SX4](=O)(=O)[NH,NH2]",
    "[NX3][CX3](=[OX1])[NX3]",
    "[NH]([CX3]=O)[CX3]=O",
    "[OX2]([#6])[#6]",
    "[#6]#[NX1]",
    "[CX4](F)(F)F",
    "[CH3]",
    "[CH2]",
    "[CH1;X4]",
    "[CX4;H0]",
    "[N+](=O)[O-]",
    "[N;H1,H2]-[C,S](=O)",
    "[N;H1,H2]-[c]1[n][c,n][c,n][c,n][c,n]1",
    "[nH0]1[c,n][c,n][c,n]([NX3])[c,n][c,n]1",
    "[NX3]-[NX3]",
    "[NX3]-[OX2]",
    "[CX3]=[NX2]",
    "[S;X2]",
    "[c]-[c]",
    "[!#6;!#1]~[CX4]~[!#6;!#1]",
    "[N;H1,H2]~*~*~[O,N;H0]",
    "[S;X4](=O)(=O)[NH][c]",
    "[N;X3;+0;!$(N-C=O);!$(N-S(=O)=O)]-[c]",
    "[c]-[$(C#N),$(C(F)(F)F),$(C=O),$(S(=O)=O),$([N+](=O)[O-])]",
    "S1C(=O)[NH]C(=O)C1",
    "[o,n,s]~[nH]~[c](=O)",
    "[NX3]([OH])C(=O)",
)
_WIDTH = 1 << 20
_MASK = (1 << 64) - 1
_MULT = 11400714819323198485
_WEIGHTS = (0.32, 0.17, 0.24, 0.08, 0.19)
_POWERS = (0.68, 0.57, 0.54, 0.65, 0.58)

def _fraction(p):
    return 1./(1.+math.exp(max(-30., min(30., -1.7*p))))

def _resonance(atoms, z, ar, h, q, hal, dist, rings, matches):
    sites = {v[1] for v in matches[35]}
    ewg = {v[0] for v in matches[36]}
    pyr = {i for i, a in enumerate(atoms)
           if z[i] == 7 and ar[i] and q[i] == 0
           and h[i] == 0 and a.GetDegree() == 2}
    donors = {i for i, a in enumerate(atoms)
              if z[i] == 7 and ar[i] and q[i] == 0
              and a.GetTotalDegree() == 3}
    acids, bases = [], []
    aromatic = [r for r in rings if all(ar[j] for j in r)]
    amid = 0.
    for c in {v[0] for v in matches[3]}:
        ns = np.flatnonzero((dist[c] == 1) & (z == 7))
        p = 13.25 if len(ns) >= 3 else 11.95
        penalty = 0.
        for n in ns:
            for j in np.flatnonzero((dist[n] == 1) & ar & (z == 6)):
                rr = {k for r in aromatic if j in r for k in r}
                aza = rr & pyr
                delta = 2.60 + 1.75*min(3, len(aza)) + 0.65*len(rr & ewg)
                delta += 0.40*any(dist[j, k] == 1 for k in aza)
                delta += 0.40*np.count_nonzero(hal & (dist[j] <= 4))
                penalty = max(penalty, delta)
        amid = max(amid, 0.25+0.75*_fraction(p-penalty-7.4))
    for kind in (34, 7):
        for match in matches[kind]:
            i = match[-1]
            d = dist[i]
            n1 = sum(d[j] == 1 for j in pyr)
            n2 = sum(d[j] == 2 for j in pyr)
            n3 = sum(d[j] == 3 for j in pyr)
            five = any(i in r and len(r) == 5 for r in aromatic)
            ew = sum(0.65 if d[j] == 2 else 1.
                     for j in ewg if 0 < d[j] <= 3)
            nhal = np.count_nonzero(hal & (d <= 4))
            if kind == 34:
                p = 8.65 - 1.35*n1 - 0.58*n2 - 0.95*n3
                p -= 0.67*five + 0.83*ew + 0.27*nhal
                acids.append(_fraction(7.4-p))
            else:
                p = 10.05 - 0.55*n1 - 0.55*n2 - 0.83*n3
                p -= 1.42*ew + 0.46*nhal
                acids.append(0.78*_fraction(7.4-p))
    for r in aromatic:
        rr = set(r)
        ns = rr & pyr
        for i in ns:
            d = dist[i]
            ew = len(ewg & rr)
            nhal = np.count_nonzero(hal & (d <= 3))
            if len(r) == 6:
                p = 5.30 - 2.1*(len(ns)-1) - 0.98*ew - 0.42*nhal
                for j in sites & rr:
                    p += {1: 1.40, 2: 0.40, 3: 3.22}.get(int(d[j]), 0.)
                p -= 0.45*sum(z[j] in (8, 16) for j in rr)
                bases.append(_fraction(p-7.4))
            elif len(r) == 5 and donors & rr:
                conj = any(d[j] == 2 for j in donors & rr)
                p = (7.05 if conj else 3.1) - 2.8*(len(ns)-1)
                p -= 0.97*ew + 0.45*nhal
                p += 0.65*len(sites & rr)
                bases.append(_fraction(p-7.4))
    a = max(acids + [0.18*bool(matches[15]), 0.88*bool(matches[37]),
                     0.53*bool(matches[38]), 0.16*bool(matches[39])])
    b = max(bases + [0.])
    return a, b, amid, [sum(acids), sum(bases), len(pyr), len(donors),
                        len(sites), len(ewg)]

def _describe(m, pats):
    atoms = list(m.GetAtoms())
    z = np.array([a.GetAtomicNum() for a in atoms])
    q = np.array([a.GetFormalCharge() for a in atoms])
    ar = np.array([a.GetIsAromatic() for a in atoms], dtype=bool)
    h = np.array([a.GetTotalNumHs() for a in atoms])
    cyc = np.array([a.IsInRing() for a in atoms], dtype=bool)
    het = (z != 6) & (z != 1)
    hal = (z == 9) | (z == 17) | (z == 35) | (z == 53)
    polar = (z == 7) | (z == 8) | (z == 16)
    dist = Chem.GetDistanceMatrix(m)
    matches = [m.GetSubstructMatches(p) for p in pats]
    counts = [len(v) for v in matches]
    rings = m.GetRingInfo().AtomRings()
    weak_a, weak_b, amid, extra = _resonance(
        atoms, z, ar, h, q, hal, dist, rings, matches)
    tetra = sum(len(r) == 5 and sum(z[j] == 7 for j in r) == 4
                and any(h[j] > 0 or q[j] < 0 for j in r if z[j] == 7)
                for r in rings)
    acid_n = counts[0] + counts[1] + counts[2] + tetra
    plus = max(0, int(q[q > 0].sum())-counts[23])
    minus = max(0, int(-q[q < 0].sum())-counts[23])
    acid = max(weak_a, min(1., float(acid_n+minus)))
    bcounts = np.zeros(12)
    strengths, pkas = [], []
    hydration = 0.
    aliphatic = np.zeros(3)
    for i in np.flatnonzero((z == 7) & ~ar & (q == 0)):
        a = atoms[int(i)]
        if a.GetTotalDegree() != 3:
            continue
        neigh = list(a.GetNeighbors())
        if not neigh or any(b.GetAtomicNum() != 6 or b.GetIsAromatic()
                            or b.GetTotalDegree() != 4 for b in neigh):
            continue
        deg = min(len(neigh), 3)
        d = dist[i]
        n2, n3, n4, n5 = [np.count_nonzero((d == j) & het)
                           for j in (2, 3, 4, 5)]
        a2 = np.count_nonzero((d == 2) & ar)
        a3 = np.count_nonzero((d == 3) & ar)
        beta_f = np.count_nonzero((d == 3) & hal)
        pka = (0., 10.35, 10.65, 10.05)[deg]
        pka += 0.25*cyc[i] - 0.9*a2 - 0.10*min(3, a3)
        pka -= 2.40*n2 + 1.08*n3 + 0.43*n4 + 0.15*n5
        pka -= 0.30*beta_f
        pka = min(11.5, max(2., pka))
        pkas.append(pka)
        strengths.append(1./(1.+math.exp((7.5-pka)*1.55)))
        bcounts[deg-1] += 1
        bcounts[3:] += (cyc[i], n2, n3, n4, a2, a3, beta_f,
                        pka >= 9., 7. < pka < 9.)
        high = max(0., pka-8.65)
        aliphatic[deg-1] = max(aliphatic[deg-1], high)
        weight = 0.42 + 0.14*(deg < 3) + 0.24/math.sqrt(max(1, polar.sum()))
        hydration = max(hydration, weight*high)
    base_n = len(strengths)
    base = max(strengths + [amid, min(1., float(plus)), 0.84*weak_b])
    strength = max([0.] + [(p-7.4)/3. for p in pkas] +
                   [1.15*amid, min(1., float(plus)), 0.43*weak_b])
    total = sum(strengths) + amid + plus + 0.74*weak_b
    lp, mr = rd.CalcCrippenDescriptors(m)
    lp = float(np.clip(lp, -4., 10.))
    mw = rd.CalcExactMolWt(m)
    psa = rd.CalcTPSA(m)
    asa = rd.CalcLabuteASA(m)
    donors = rd.CalcNumHBD(m)
    acceptors = rd.CalcNumHBA(m)
    rot = rd.CalcNumRotatableBonds(m)
    arom = rd.CalcNumAromaticRings(m)
    sp3 = rd.CalcFractionCSP3(m)
    ha = max(1, m.GetNumHeavyAtoms())
    prior = 0.65 + 0.64*lp - 0.98*base - 1.28*acid
    prior -= 0.24*min(2., max(0., total-base))
    prior -= hydration
    prior -= 0.20*min(1, acid_n)*max(0., lp-3.5)
    prior = min(4.5, max(-1.5, prior))
    peak = max(pkas+[7.4])
    loss = max(2.9*min(1, acid_n), peak-7.4)
    anchor = 0.65 + 0.64*lp-loss
    tail = max(0., min(1., (lp-4.)/3.))
    ion = max(0., min(1., (loss-1.2)/1.7))
    alk = max(0., min(1., (peak-9.2)/1.45))
    simple = 0.72*(alk*sp3)**2/max(1, polar.sum())**1.5
    blend = max(0.55*(tail*ion)**2, simple)
    core = [
        (lp-3.)/1.85, (psa-75.)/75., donors/2.8,
        acceptors/7., (ha-27.)/24., arom/4., rot/12.,
        0.85*base, 0.56*strength, 1.10*acid,
        0.45*min(2., total), 0.40*amid,
        0.42*min(2, plus), 0.42*min(2, minus),
        0.42*hydration, (prior-2.2)/2.1,
    ]
    groups = [
        lp, mr, mw, psa, donors, acceptors, rot, arom, ha,
        sp3, rd.CalcNumAliphaticRings(m),
        rd.CalcNumAromaticHeterocycles(m), rd.CalcNumSaturatedRings(m),
        rd.CalcNumHeterocycles(m), rd.CalcNumBridgeheadAtoms(m),
        rd.CalcNumSpiroAtoms(m), len(rings), sum(len(r) <= 4 for r in rings),
        sum(len(r) >= 7 for r in rings), ar.sum(), cyc.sum(),
        het.sum(), polar.sum(), hal.sum(), h.sum(),
        (ar & (z == 6)).sum(), (ar & (z == 7)).sum(),
        (polar & (h > 0)).sum(), (polar & ~cyc).sum(),
        (cyc & ~ar & (z == 6)).sum(), (het & cyc).sum(),
        lp/ha, psa/ha, mr/ha, mw/ha, rot/ha, donors/ha,
        acceptors/ha, ar.sum()/ha, het.sum()/ha,
        acid_n, tetra, base_n, base, strength, total, acid, plus, minus,
        acid*base, max(pkas + [0.]), sum(strengths),
        prior, lp*acid, lp*base, psa*base, lp*donors,
        asa, asa-psa, psa/max(asa, 1.), weak_a, weak_b,
        hydration, hydration*base, hydration*psa,
    ]
    groups.extend(aliphatic)
    groups.extend(extra)
    groups.extend(np.count_nonzero(z == t)
                  for t in (6, 7, 8, 9, 15, 16, 17, 35, 53))
    groups.extend(counts)
    groups.extend(bcounts)
    groups.extend(rd.SlogP_VSA_(m))
    groups.extend(rd.SMR_VSA_(m))
    groups.extend(rd.PEOE_VSA_(m))
    connected = dist < 1.e5
    valid = connected & (dist > 0)
    pp = valid & polar[:, None] & polar[None, :]
    ph = valid & polar[:, None] & (z == 6)[None, :]
    groups.extend([
        np.max(np.where(connected, dist, 0.)),
        dist[valid].mean() if valid.any() else 0.,
        dist[pp].mean() if pp.any() else 0.,
        dist[ph].mean() if ph.any() else 0.,
    ])
    for lo, hi in ((1, 2), (3, 3), (4, 5), (6, 8), (9, 30)):
        shell = (dist >= lo) & (dist <= hi)
        groups.extend([np.count_nonzero(shell & pp)/2.,
                       np.count_nonzero(shell & ph)/ha])
    no = (z == 7) | (z == 8)
    nearest = np.min(np.where(no[None, :], dist, 9.), axis=1)
    carbon = z == 6
    local = np.exp(-0.68*dist)
    exposed = 1./local.sum(axis=1)
    proximity = local @ no.astype(float)
    groups.extend([
        np.count_nonzero(carbon & (nearest >= 3)),
        np.count_nonzero(carbon & (nearest >= 4)),
        np.count_nonzero(carbon & ar & (nearest >= 3)),
        np.minimum(nearest[carbon], 6.).sum()/ha,
        np.max(np.minimum(nearest, 6.)),
        exposed[no].sum(), exposed[carbon].sum(),
        exposed[no & (h > 0)].sum(),
        proximity[carbon].sum()/ha, np.sum(exposed*proximity)/ha,
    ])
    es = np.asarray(EStateIndices(m), dtype=np.float64)
    for mask in (carbon & ar, carbon & ~ar, z == 7, z == 8,
                 no & (h > 0), no & (h == 0), hal):
        v = es[mask]
        groups.extend((v.min(), v.max()) if v.size else (0., 0.))
    return (prior, anchor, blend), core, groups

def _represent(smiles):
    pats = tuple(Chem.MolFromSmarts(s) for s in _PATTERNS)
    prior, core, desc = [], [], []
    buffers = [([], [], [0]) for _ in _WEIGHTS]
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            m = Chem.MolFromSmiles("C")
        p, g, x = _describe(m, pats)
        prior.append(p)
        core.append(g)
        desc.append(x)
        fps = (
            rd.GetMorganFingerprint(m, 2),
            rd.GetMorganFingerprint(m, 2, useFeatures=True),
            rd.GetAtomPairFingerprint(m, minLength=1, maxLength=12),
            rd.GetTopologicalTorsionFingerprint(m),
            Chem.UnfoldedRDKFingerprintCountBased(
                m, minPath=2, maxPath=5, useHs=False, branchedPaths=False),
        )
        for fp, buf in zip(fps, buffers):
            val, ind, ptr = buf
            for k, v in fp.GetNonzeroElements().items():
                ind.append(((int(k)*_MULT) & _MASK) >> 44)
                val.append(v)
            ptr.append(len(ind))
    mats = []
    for (val, ind, ptr), power in zip(buffers, _POWERS):
        a = sparse.csr_matrix((np.asarray(val, dtype=np.float64),
                               np.asarray(ind, dtype=np.int32),
                               np.asarray(ptr, dtype=np.int32)),
                              shape=(len(prior), _WIDTH))
        a.sum_duplicates()
        a.sort_indices()
        np.power(a.data, power, out=a.data)
        mats.append(a)
    x = np.asarray(desc, dtype=np.float64)
    np.nan_to_num(x, copy=False, nan=0., posinf=0., neginf=0.)
    return np.asarray(prior), np.asarray(core), x, tuple(mats)

def _scale(x, center, spread):
    out = np.clip((x-center)/spread, -4., 4.)
    out[:, -14:] *= np.minimum(1., 27./np.maximum(1., x[:, 8:9]))
    return out

def _kernel(left, right):
    g, x, fps = left
    h, y, refs = right
    near = cdist(g, h, metric="sqeuclidean")
    near *= -0.40
    np.exp(near, out=near)
    k = 0.58*near
    k += 1.
    k += 0.16*(g @ h.T)
    k += 0.0040*(x @ y.T)
    r = cdist(x, y, metric="sqeuclidean")
    r *= 1.9/x.shape[1]
    np.sqrt(r, out=r)
    k += 0.28*(1.+r)*np.exp(-r)
    del r
    ion = cdist(g[:, 7:15], h[:, 7:15], metric="sqeuclidean")
    ion *= -1.15
    np.exp(ion, out=ion)
    near *= 0.22
    near += 0.48
    near += 0.06*ion
    del ion
    for a, b, weight in zip(fps, refs, _WEIGHTS):
        aa = np.asarray(a.multiply(a).sum(axis=1)).ravel()
        bb = np.asarray(b.multiply(b).sum(axis=1)).ravel()
        dot = (a @ b.T).toarray()
        denom = aa[:, None] + bb[None, :]
        denom -= dot
        np.maximum(denom, 1.e-12, out=denom)
        np.divide(dot, denom, out=denom)
        k += (0.21*weight)*denom
        del denom
        dot *= (1./np.sqrt(np.maximum(aa, 1.e-12)))[:, None]
        dot *= (1./np.sqrt(np.maximum(bb, 1.e-12)))[None, :]
        dot *= weight
        dot *= near
        k += dot
        del dot
    return k

def _reweight(inv, initial, target, noise):
    n = len(target)
    diag = inv.diagonal()
    precision = diag
    a = initial
    extra = np.zeros(n)
    rows = np.arange(n)[:, None]
    for turn in range(3):
        var = 1./np.maximum(precision, 1.e-12)
        clean = np.maximum(var-extra, noise)
        z2 = (a*var)**2/clean
        scale = 0.5*(z2.mean()+np.median(z2)/0.4549364231)
        excess = np.clip(z2/max(3.24*scale, 1.e-12)-1., 0., 8.)
        proposed = np.sqrt(0.115*clean)*excess
        extra = proposed if turn == 0 else 0.28*extra+0.72*proposed
        if turn == 2:
            break
        j = np.flatnonzero(extra > 1.e-10)
        if not j.size:
            break
        root = np.sqrt(extra[j])
        u = np.where(rows >= j, inv[:, j], inv[j, :].T)
        u *= root[None, :]
        small = u[j, :]*root[:, None]
        small.flat[::j.size+1] += 1.
        f = cho_factor(small, lower=True, check_finite=False)[0]
        w = solve_triangular(f, u.T, lower=True, check_finite=False)
        precision = diag-np.einsum("ij,ij->j", w, w)
        a = initial-w.T @ (w @ target)
        del w, u, small, f
    return extra

def fit(smiles, y):
    prior, g, raw, fps = _represent(smiles)
    center = raw.mean(axis=0)
    spread = np.maximum(raw.std(axis=0), 0.22)
    refs = (g, _scale(raw, center, spread), fps)
    k = _kernel(refs, refs)
    target = np.asarray(y, dtype=np.float64)-prior[:, 0]
    noise = 0.048 + 0.044*(raw[:, 8]/28.)**2
    step = len(smiles)+1
    k.flat[::step] += noise
    f = cho_factor(k.T, lower=True, overwrite_a=False, check_finite=False)
    a = cho_solve(f, target, check_finite=False)
    inv, info = dpotri(f[0], lower=1, overwrite_c=1)
    if info == 0:
        k.flat[::step] += _reweight(inv, a, target, noise)
    del inv, f, a
    f = cho_factor(k.T, lower=True, overwrite_a=True, check_finite=False)
    alpha = cho_solve(f, target, check_finite=False)
    return refs, center, spread, alpha

def predict(state, smiles):
    refs, center, spread, alpha = state
    result = np.empty(len(smiles), dtype=np.float64)
    for start in range(0, len(smiles), 192):
        end = min(start+192, len(smiles))
        prior, g, raw, fps = _represent(smiles[start:end])
        query = (g, _scale(raw, center, spread), fps)
        pred = prior[:, 0] + _kernel(query, refs) @ alpha
        result[start:end] = pred + prior[:, 2]*(prior[:, 1]-pred)
    return np.clip(result, -1.5, 4.5)
