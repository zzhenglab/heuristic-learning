import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import rdPartialCharges

def add(f, key, value):
    if value:
        f[key] = f.get(key, 0.0) + float(value)

def carbonyls(z, h, nb):
    out = [""] * len(z)
    for i, links in enumerate(nb):
        if z[i] != 6:
            continue
        if not any(b == 2 and z[j] in (8, 16) for j, b in links):
            continue
        oxy = [j for j, b in links if z[j] == 8 and b in (1, 1.5)]
        nit = [j for j, b in links if z[j] == 7 and
               (b == 1 or (b == 1.5 and len(nb[j]) + h[j] == 3))]
        if nit and oxy:
            out[i] = "carbamate"
        elif len(nit) > 1:
            out[i] = "urea"
        elif nit:
            out[i] = "amide"
        elif any(h[j] for j in oxy):
            out[i] = "acid"
        elif len(oxy) > 1:
            out[i] = "carbonate"
        elif oxy:
            out[i] = "ester"
        elif any(z[j] == 16 and b == 1 for j, b in links):
            out[i] = "thioester"
        elif h[i]:
            out[i] = "aldehyde"
        else:
            out[i] = "ketone"
    return out

def resonance(m, z, h, ar, nb, fc, co):
    n = len(z)
    paths = {}
    enones = {}
    for c, kind in enumerate(co):
        if not kind:
            continue
        ox = [j for j, b in nb[c] if b == 2 and z[j] in (8, 16)]
        if not ox:
            continue
        o = ox[0]
        stack = [(c,)]
        while stack:
            path = stack.pop()
            depth = (len(path) - 1) // 2
            for j, b in nb[path[-1]]:
                if j in path or b not in (1, 1.5):
                    continue
                if z[j] == 7 and fc[j] == 0 and len(nb[j]) + h[j] == 3:
                    if any(w >= 2 for k, w in nb[j]):
                        continue
                    key = (o, j, c)
                    paths[key] = min(depth, paths.get(key, 3))
                elif z[j] == 6 and depth < 2:
                    for k, w in nb[j]:
                        if k not in path and z[k] == 6 and w in (1.5, 2):
                            stack.append(path + (j, k))
                            if (depth == 0 and w == 2 and b == 1 and
                                    not ar[c] and not ar[j] and not ar[k]):
                                enones[(o, c, k)] = j
    incoming = np.zeros(n)
    outgoing = np.zeros(n)
    for (o, j, c), depth in paths.items():
        w = 0.61 ** depth
        incoming[o] += w
        outgoing[j] += w
    shift = np.zeros(n)
    strength = np.zeros(n)
    moment = 0.0
    for (o, j, c), depth in paths.items():
        w = 0.61 ** depth
        w /= max(1.0, outgoing[j]) * math.sqrt(max(1.0, incoming[o]))
        if ar[c]:
            w *= 1.19
        if z[o] == 16:
            w *= 0.71
        if co[c] in ("ester", "acid", "carbonate", "carbamate"):
            w *= 0.79
        shift[o] -= 0.225 * w
        shift[j] += 0.225 * w
        strength[o] += w
        moment += w * (1.0 + 0.51 * depth)
    branches = np.zeros(n)
    for o, c, k in enones:
        branches[o] += 1.0
    for (o, c, k), j in enones.items():
        alkyl = sum(z[t] == 6 and b == 1 for t, b in nb[k])
        w = 0.34 + 0.117 * alkyl
        if not m.GetBondBetweenAtoms(c, j).IsInRing():
            w *= 0.77
        if co[c] not in ("ketone", "aldehyde"):
            w *= 0.58
        if z[o] == 16:
            w *= 0.71
        w /= (1.0 + incoming[o]) * math.sqrt(branches[o])
        shift[o] -= 0.225 * w
        shift[k] += 0.225 * w
        strength[o] += 0.67 * w
        moment += 1.25 * w
    for j in range(n):
        if z[j] != 7 or ar[j] or fc[j] or len(nb[j]) + h[j] != 3:
            continue
        sites = []
        hinder = 0
        for c, b in nb[j]:
            if z[c] != 6 or b != 1:
                continue
            if not ar[c] and all(t == 1 for k, t in nb[c]):
                hinder += max(0, len(nb[c]) - 2)
            for k, t in nb[c]:
                if z[k] == 7 and not fc[k] and k != j:
                    if t == 2 or (t == 1.5 and len(nb[k]) == 2 and not h[k]):
                        sites.append(k)
        if sites:
            w = 0.55 / (1.0 + 0.60 * hinder + outgoing[j])
            w *= 0.8 + 0.1 * min(2, len(sites))
            shift[j] += 0.225 * w
            for k in sites:
                shift[k] -= 0.225 * w / len(sites)
            moment += w
    return shift, strength, moment

def polar_type(i, z, h, ar, nb, fc, co):
    links = nb[i]
    ne = [j for j, b in links]
    acyl = [co[j] for j in ne if co[j]]
    conjugated = any(ar[j] for j in ne)
    unsat = any(b == 2 for j, b in links)
    if z[i] == 8:
        if h[i]:
            if acyl:
                return "acidOH", 0.05, 1.45
            if conjugated:
                return "phenol", 0.58, 1.28
            if any(z[j] != 6 for j in ne):
                return "heteroOH", 0.55, 1.13
            if any(any(b == 2 for k, b in nb[j]) for j in ne):
                return "enol", 0.65, 1.20
            return "alcohol", 0.96, 1.0
        if ar[i]:
            if acyl:
                return "esterO", 0.20, 0.0
            return "furan", 0.38, 0.0
        if len(ne) == 1:
            j = ne[0]
            if z[j] == 7:
                if sum(z[k] == 8 for k, b in nb[j]) >= 2:
                    return "nitroO", 0.35, 0.0
                return "NO", 1.12, 0.0
            if z[j] == 16:
                count = sum(z[k] == 8 and b == 2 for k, b in nb[j])
                if count > 1:
                    return "sulfoneO", 0.98, 0.0
                return "sulfoxideO", 1.45, 0.0
            if z[j] == 15:
                return "phosphoryl", 1.47, 0.0
            if co[j]:
                if co[j] in ("amide", "urea", "carbamate"):
                    strength = 1.35
                elif co[j] in ("acid", "ester", "carbonate"):
                    strength = 0.76
                else:
                    strength = 1.0
                return "carbonyl" + co[j], strength, 0.0
            return "terminalO", 0.96, 0.0
        if acyl:
            return "esterO", 0.20, 0.0
        if any(z[j] in (15, 16) for j in ne):
            return "phosphateO", 0.28, 0.0
        if any(z[j] in (7, 8) for j in ne):
            return "peroxideO", 0.47, 0.0
        if conjugated:
            return "arylEther", 0.64, 0.0
        return "ether", 0.86, 0.0
    if z[i] == 7:
        if fc[i] > 0:
            if sum(z[j] == 8 for j in ne) >= 2:
                return "nitroN", 0.0, 0.0
            return "positiveN", 0.0, 0.85 if h[i] else 0.0
        if acyl and (not ar[i] or len(ne) + h[i] == 3):
            return "amideN", 0.0, 0.87 if h[i] else 0.0
        if ar[i]:
            if h[i] or len(ne) >= 3:
                return "pyrrole", 0.0, 0.89 if h[i] else 0.0
            return "pyridine", 1.02, 0.0
        if any(b == 3 for j, b in links):
            return "nitrile", 0.69, 0.0
        if any(z[j] in (15, 16) and
               any(z[k] == 8 and b == 2 for k, b in nb[j]) for j in ne):
            return "sulfonamideN", 0.0, 1.0 if h[i] else 0.0
        if unsat:
            return "imine", 0.91, 0.62 if h[i] else 0.0
        if conjugated:
            return "aniline", 0.76, 0.73 if h[i] else 0.0
        if any(z[j] in (7, 8) for j in ne):
            return "heteroN", 0.76, 0.63 if h[i] else 0.0
        return "amine", 1.24, 0.51 if h[i] else 0.0
    if z[i] == 16:
        if ar[i]:
            return "thiophene", 0.24, 0.0
        if h[i]:
            return "thiol", 0.31, 0.24
        ox = sum(z[j] == 8 and b == 2 for j, b in links)
        if ox:
            return "oxidizedS" + str(ox), 0.0, 0.0
        if unsat:
            return "thione", 0.56, 0.0
        return "sulfide", 0.54, 0.0
    if z[i] == 15:
        return "phosphorus", 0.0, 0.0
    return "", 0.0, 0.0

def electrostatics(m, f, shift):
    mh = Chem.AddHs(m)
    rdPartialCharges.ComputeGasteigerCharges(mh)
    atoms = list(mh.GetAtoms())
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in atoms])
    q[~np.isfinite(q)] = 0.0
    q = np.clip(q, -1.2, 1.2)
    q[:len(shift)] += shift
    z = np.array([a.GetAtomicNum() for a in atoms])
    d = Chem.GetDistanceMatrix(mh)
    radii = {1: 1.14, 6: 1.72, 7: 1.56, 8: 1.48, 9: 1.49,
             15: 1.84, 16: 1.82, 17: 1.79, 35: 1.92, 53: 2.06}
    r = np.array([radii.get(k, 1.8) for k in z])
    heavy = (z != 1).astype(float)
    burial = (d == 2).dot(heavy) + 0.47 * (d == 3).dot(heavy)
    r = r + 0.055 * burial
    hh = (z == 1).astype(float)
    dist = 1.48 * np.power(d, 0.80) - 0.37 * (hh[:, None] + hh[None, :])
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)
    rr = r[:, None] * r[None, :]
    r2 = dist * dist
    invgb = 1.0 / np.sqrt(r2 + rr * np.exp(-0.25 * r2 / rr))
    potential = invgb.dot(q)
    born = float(q.dot(potential))
    n = len(shift)
    dielectric = 0.5 * 332.0637 * (1.0 - 1.0 / 78.4)
    prior = -dielectric * float(shift.dot(invgb[:n, :n].dot(shift)))
    add(f, "born", 27.0 * born)
    add(f, "charge2", 2.6 * q.dot(q))
    add(f, "abscharge", 0.87 * np.abs(q).sum())
    add(f, "buriedcharge", 0.42 * np.dot(burial, q * q))
    add(f, "posmax", 1.6 * max(0.0, q.max()))
    add(f, "negmax", 1.6 * min(0.0, q.min()))
    for i, atom in enumerate(atoms):
        if z[i] == 1:
            ne = atom.GetNeighbors()
            if not ne:
                continue
            key = "H" + ne[0].GetSymbol()
            add(f, "q" + key, q[i] * 1.65)
            add(f, "q2" + key, q[i] * q[i] * 4.4)
        else:
            key = atom.GetSymbol()
            add(f, "q" + key, q[i] * 1.33)
            add(f, "q2" + key, q[i] * q[i] * 2.5)
            add(f, "gb" + key, q[i] * potential[i] * 9.0)
            amp = 0.12 if z[i] == 6 else 0.29
            for k in range(-5, 5):
                v = q[i] / 0.105 - k
                if abs(v) < 2.7:
                    add(f, "qbin" + key + str(k), amp * math.exp(-0.68 * v * v))
    return q[:n], born, float(np.abs(q).sum()), prior

def hbond_geometry(m, i, j, ar, tors, weight):
    path = Chem.GetShortestPath(m, i, j)
    for k in range(1, len(path) - 1):
        a, b, c = path[k - 1:k + 2]
        if ar[a] and ar[b] and ar[c]:
            if (m.GetBondBetweenAtoms(a, b).GetIsAromatic() and
                    m.GetBondBetweenAtoms(b, c).GetIsAromatic()):
                return 0.0
    for k in range(1, len(path) - 2):
        bond = m.GetBondBetweenAtoms(path[k], path[k + 1])
        if (bond.GetBondTypeAsDouble() == 1 and not bond.IsInRing()
                and not bond.GetIsConjugated()):
            add(tors, bond.GetIdx(), weight)
    return 1.0

def vicinal_orientation(m, i, j, z, h, nb):
    if len(nb[i]) != 1 or len(nb[j]) != 1:
        return 0.0
    a = nb[i][0][0]
    b = nb[j][0][0]
    bond = m.GetBondBetweenAtoms(a, b)
    if bond is None or bond.IsInRing() or bond.GetBondTypeAsDouble() != 1:
        return 0.0
    parity = -1.0
    for center, polar, partner in ((a, i, b), (b, j, a)):
        if z[center] != 6 or h[center] != 1 or len(nb[center]) != 3:
            return 0.0
        tag = int(m.GetAtomWithIdx(center).GetChiralTag())
        if tag not in (1, 2):
            return 0.0
        order = [k for k, w in nb[center]]
        positive = order[(order.index(polar) + 1) % 3] == partner
        parity *= (3 - 2 * tag) * (1 if positive else -1)
    return parity

def features(smi):
    m = Chem.MolFromSmiles(smi)
    atoms = list(m.GetAtoms())
    n = len(atoms)
    z = [a.GetAtomicNum() for a in atoms]
    h = [a.GetTotalNumHs() for a in atoms]
    ar = [a.GetIsAromatic() for a in atoms]
    fc = [a.GetFormalCharge() for a in atoms]
    ring = [a.IsInRing() for a in atoms]
    nb = [[(b.GetOtherAtomIdx(i), b.GetBondTypeAsDouble())
           for b in a.GetBonds()] for i, a in enumerate(atoms)]
    d = Chem.GetDistanceMatrix(m)
    co = carbonyls(z, h, nb)
    shift, strength, moment = resonance(m, z, h, ar, nb, fc, co)
    p = [polar_type(i, z, h, ar, nb, fc, co) for i in range(n)]
    group = [v[0] for v in p]
    acc = np.array([v[1] for v in p])
    don = np.array([v[2] for v in p])
    for i in range(n):
        if strength[i] and z[i] == 8:
            ref = 1.0 if group[i] in (
                "carbonylamide", "carbonylurea", "carbonylcarbamate") else 0.0
            acc[i] += 0.35 * (strength[i] - ref)
    hal = (9, 17, 35, 53)
    nhal = sum(k in hal for k in z)
    npol = sum(k in (7, 8, 15, 16) for k in z)
    nr = m.GetRingInfo().NumRings()
    rot = rd.CalcNumRotatableBonds(m)
    lp, mr = rd.CalcCrippenDescriptors(m)
    psa = rd.CalcTPSA(m)
    asa = rd.CalcLabuteASA(m)
    f = {"constant": 3.0}
    l = {}
    q, born, absq, prior = electrostatics(m, f, shift)
    add(f, "logP", lp * 0.81)
    add(f, "refractivity", mr * 0.043)
    add(f, "area", asa * 0.024)
    add(f, "psa", psa * 0.055)
    add(f, "acceptors", rd.CalcNumHBA(m) * 0.91)
    add(f, "donors", rd.CalcNumHBD(m) * 1.03)
    add(f, "basicity", acc.sum() * 2.21)
    add(f, "acidity", don.sum() * 1.88)
    add(f, "rings", nr * 0.43)
    add(f, "aromrings", rd.CalcNumAromaticRings(m) * 0.53)
    add(f, "rotatable", rot * 0.14)
    add(f, "hydrogen", sum(h) * 0.065)
    add(f, "aromatic", sum(ar) * 0.26)
    add(f, "halogens", nhal * 0.34)
    add(f, "polar", npol * 0.54)
    add(f, "multipolar", max(0.0, acc.sum() + don.sum() - 2.0) * 0.45)
    for r in m.GetRingInfo().AtomRings():
        kind = "ar" if all(ar[i] for i in r) else "al"
        add(f, "ring" + kind + str(min(8, len(r))), 0.27)
        if any(z[i] != 6 for i in r):
            add(f, "heteroring" + kind, 0.31)
    elem = [a.GetSymbol() for a in atoms]
    base = []
    for i in range(n):
        t = elem[i].lower() if ar[i] else elem[i]
        if co[i]:
            t = "CO"
        elif group[i] == "amideN":
            t = "N"
        elif z[i] == 6 and not ar[i]:
            if any(b == 3 for j, b in nb[i]):
                t += "t"
            elif any(b == 2 for j, b in nb[i]):
                t += "d"
        if fc[i]:
            t += str(fc[i])
        base.append(t)
    node = [base[i] + "H" + str(h[i]) for i in range(n)]
    shell = []
    for i in range(n):
        around = sorted((int(2 * b), base[j]) for j, b in nb[i])
        shell.append(node[i] + str(around))
    for i in range(n):
        carbon = z[i] == 6
        halo = z[i] in hal
        es = 0.19 if carbon else (0.65 if halo else 0.92)
        add(f, "element" + elem[i], es)
        add(f, "core" + base[i], 0.18 if carbon else 0.42)
        if ring[i]:
            add(f, "cyclic" + base[i], 0.075 if carbon else 0.29)
        if co[i]:
            add(f, "carbonyl", 0.75)
            add(f, "acyl" + co[i], 0.66)
        if not carbon and h[i]:
            add(f, "heteroH", 0.62 * h[i])
            add(f, "hydrogens" + elem[i], 0.47 * h[i])
        n2 = int(np.count_nonzero(d[i] == 2))
        n3 = int(np.count_nonzero(d[i] == 3))
        n4 = int(np.count_nonzero(d[i] == 4))
        crowd = n2 + 0.53 * n3 + 0.24 * n4
        shield = 1.0 - math.exp(-0.18 * crowd)
        if group[i]:
            g = group[i]
            add(f, "group" + g, 0.94)
            add(f, "protons" + g + str(h[i]), 0.43)
            add(f, "shieldA", acc[i] * shield * 1.55)
            add(f, "shieldD", don[i] * shield * 1.34)
            add(f, "shield" + g, shield * 0.72)
            add(f, "localcharge" + g, q[i] * 1.15)
            add(f, "nearA", acc[i] * min(n2, 5) * 0.17)
            add(f, "nearD", don[i] * min(n2, 5) * 0.15)
            if any(ar[j] for j, b in nb[i]):
                add(f, "aryl" + g, 0.39)
            if ring[i]:
                add(f, "inring" + g, 0.34)
        if halo:
            add(f, "haloshield" + elem[i], shield * 0.49)
            for j, b in nb[i]:
                add(f, "haloenv" + elem[i] + base[j], 0.38)
                add(f, "haloh" + elem[i] + str(h[j]), 0.21)
        scale = 0.102 if carbon else (0.196 if halo else 0.312)
        add(l, "atom" + node[i], scale)
        add(l, "s1" + shell[i], scale * 0.89)
        env = sorted((int(2 * b), node[j]) for j, b in nb[i])
        add(l, "h1" + node[i] + str(env), scale * 0.68)
        env2 = sorted((int(2 * b), shell[j]) for j, b in nb[i])
        add(l, "s2" + shell[i] + str(env2), scale * 0.49)
        if group[i] or halo:
            second = sorted(base[j] for j in range(n) if d[i, j] == 2)
            add(l, "second" + (group[i] or base[i]) + str(second), scale * 0.7)
        for j, b in nb[i]:
            if j <= i:
                continue
            pair = "-".join(sorted((base[i], base[j]))) + str(int(2 * b))
            cc = carbon and z[j] == 6
            add(l, "bond" + pair, 0.075 if cc else 0.205)
            if b == 2:
                add(f, "double", 0.21)
            if b == 3:
                add(f, "triple", 0.33)
            add(f, "polbond", abs(q[i] - q[j]) * 0.57)
            add(f, "polbond2", (q[i] - q[j]) ** 2 * 0.95)
    special = [i for i in range(n) if z[i] != 6]
    hp = np.zeros(n)
    ap = np.zeros(n)
    dp = np.zeros(n)
    pairs = {}
    tors = {}
    stereo = 0.0
    for ii, i in enumerate(special):
        for j in special[ii + 1:]:
            sep = int(d[i, j])
            if sep > 7:
                continue
            label = "-".join(sorted((elem[i], elem[j])))
            typ = str(min(sep, 5))
            add(pairs, "pair" + label + typ, 1.0)
            if sep < 3:
                continue
            w = math.exp(-0.46 * max(0, sep - 3))
            a = acc[i] * acc[j] * w
            b = don[i] * don[j] * w
            c = max(acc[i] * don[j], acc[j] * don[i]) * w
            if c:
                c *= hbond_geometry(m, i, j, ar, tors, c)
            if sep == 3 and b and c:
                stereo += b * vicinal_orientation(m, i, j, z, h, nb)
            ap[i] += a
            ap[j] += a
            dp[i] += b
            dp[j] += b
            hp[i] += c
            hp[j] += c
            if sep <= 5:
                add(f, "da" + typ, c * 0.38)
                add(f, "aa" + typ, a * 0.24)
                if group[i] and group[j]:
                    gpair = "-".join(sorted((group[i], group[j])))
                    add(pairs, "groups" + gpair + typ, 1.0)
    for key, value in pairs.items():
        add(l, key, 0.226 * value ** 0.72)
    rt = 0.001987204 * 298.15
    restriction = sum(math.log(min(3.0, v)) for v in tors.values() if v > 1)
    for i in range(n):
        if group[i] == "ether" and not ring[i]:
            for j, b in nb[i]:
                if z[j] == 6 and all(t == 1 for k, t in nb[j]):
                    rivals = sum(k != i and z[k] in (7, 8, 9, 17, 35)
                                 for k, t in nb[j])
                    restriction += math.log1p(0.5 * rivals)
        if group[i] == "phenol":
            near = sum(z[j] in hal and d[i, j] == 3 and len(nb[j]) == 1
                       and ar[nb[j][0][0]] for j in special)
            restriction += math.log1p(0.5 * near * math.expm1(1.4 * don[i])) / (1 + hp[i])
        if not co[i] or not ring[i]:
            continue
        for j, b in nb[i]:
            if not m.GetBondBetweenAtoms(i, j).IsInRing():
                continue
            for k, t in nb[j]:
                if z[k] != 6 or ring[k] or t != 1:
                    continue
                if not all(w == 1 for v, w in nb[k]):
                    continue
                arms = [(1, 0)] * h[k]
                arms += [(z[v], len(nb[v])) for v, w in nb[k] if v != j]
                restriction += math.log(max(1, len(set(arms))))
    prior += rt * (math.log(3.0) * stereo + restriction)
    add(f, "closeAD", np.minimum(hp, 1.0).sum() * 0.66)
    add(f, "closeAA", np.minimum(ap, 1.0).sum() * 0.39)
    add(f, "closeDD", np.minimum(dp, 1.0).sum() * 0.45)
    add(f, "internal", np.sum(don * np.minimum(hp, 1.0)) * 0.75)
    add(f, "severalA", max(0.0, acc.sum() - 1.15) * 0.42)
    add(f, "severalD", max(0.0, don.sum() - 1.15) * 0.53)
    noise = 0.175 + 0.011 * n + 0.038 * npol + 0.012 * nhal
    amp = 0.33 + 0.074 * npol + 0.012 * n
    fpamp = 0.225 + 0.059 * npol + 0.011 * n
    locnorm = sum(v * v for v in l.values())
    u = [amp, fpamp, locnorm, noise, 0.13 * n, 0.135 * sum(ar),
         0.29 * nr, 0.14 * rot, 0.32 * lp, 0.021 * mr,
         0.017 * psa, 0.57 * don.sum(), 0.45 * acc.sum(),
         0.31 * z.count(8), 0.38 * z.count(7), 0.49 * z.count(16),
         0.46 * z.count(15), 0.29 * nhal, 0.46 * absq, 5.5 * born,
         0.41 * moment]
    return f, l, u, prior

def encode(rows, column, vocab):
    if vocab is None:
        vocab = {k: i for i, k in enumerate(sorted(
            {key for row in rows for key in row[column]}))}
    data = []
    indices = []
    ptr = [0]
    for row in rows:
        for k, v in row[column].items():
            j = vocab.get(k)
            if j is not None:
                indices.append(j)
                data.append(v)
        ptr.append(len(data))
    x = csr_matrix((np.asarray(data, dtype=float),
                    np.asarray(indices, dtype=np.int32),
                    np.asarray(ptr, dtype=np.int32)),
                   shape=(len(rows), len(vocab)))
    x.sort_indices()
    return x, vocab

def pack(x):
    return x.data, x.indices, x.indptr

def unpack(values, rows, cols):
    return csr_matrix(values, shape=(rows, cols))

def batch(x, vf, vl):
    rows = [features(s) for s in x]
    a, vf = encode(rows, 0, vf)
    b, vl = encode(rows, 1, vl)
    u = np.asarray([row[2] for row in rows], dtype=float)
    prior = np.asarray([row[3] for row in rows], dtype=float)
    return a, b, u, prior, vf, vl

def kernel(x, l, u, a, b, v):
    k = (x @ a.T).toarray()
    sim = (l @ b.T).toarray()
    k += sim
    den = u[:, 2, None] + v[None, :, 2] - sim
    k += (u[:, 1, None] * v[None, :, 1]) * sim / np.maximum(den, 1.0e-12)
    r = cdist(u[:, 4:], v[:, 4:], metric="euclidean") * math.sqrt(3.0)
    k += (u[:, 0, None] * v[None, :, 0]) * (1.0 + r) * np.exp(-r)
    return k

def fit(x, y):
    a, b, u, prior, vf, vl = batch(x, None, None)
    k = kernel(a, b, u, a, b, u)
    n = len(x)
    k[np.diag_indices(n)] += u[:, 3] ** 2 + 1.0e-8
    target = np.asarray(y, dtype=float).reshape(-1) - prior
    alpha = np.linalg.solve(k, target)
    state = (vf, vl, pack(a), pack(b), u, alpha)
    return state, n, len(set(x))

def predict(state, x):
    if len(x) == 0:
        return np.empty(0, dtype=float)
    vf, vl, pa, pb, v, alpha = state
    a = unpack(pa, len(alpha), len(vf))
    b = unpack(pb, len(alpha), len(vl))
    f, l, u, prior, vf, vl = batch(x, vf, vl)
    return prior + kernel(f, l, u, a, b, v).dot(alpha)
