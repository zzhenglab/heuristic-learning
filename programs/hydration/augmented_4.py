import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import rdPartialCharges

def _resonance(m, z, h, ar, nb, bond, oxo):
    shift = np.zeros(len(z))
    oxo_share = np.ones(len(z))
    for cycle in m.GetRingInfo().AtomRings():
        if all(ar[k] for k in cycle):
            count = sum(oxo[k] for k in cycle if z[k] == 6)
            for k in cycle:
                oxo_share[k] = max(oxo_share[k], count)
    for j in range(len(z)):
        if z[j] != 6:
            continue
        if not oxo[j]:
            accept = [k for k in nb[j] if z[k] == 7 and
                      bond[j, k] in (3, 4) and len(nb[k]) + h[k] <= 2]
            donors = [i for i in nb[j] if z[i] == 7 and not ar[i]
                      and bond[i, j] == 2 and len(nb[i]) + h[i] == 3]
            for i in donors:
                crowd = sum(max(0, len(nb[l]) - 2) for l in nb[i] if l != j)
                crowd += 0.6 * max(0, len(nb[i]) - 2)
                crowd += 1.5 * sum(oxo[l] for l in nb[i])
                for k in accept:
                    amount = 0.11 / math.sqrt(len(accept) * len(donors))
                    amount /= 1.0 + 0.48 * crowd
                    shift[k] -= amount
                    shift[i] += amount
            continue
        sinks = [k for k in nb[j] if z[k] in (8, 16) and bond[j, k] == 4]
        donors = [i for i in nb[j] if z[i] in (7, 8, 16)
                  and bond[i, j] in (2, 3)
                  and len(nb[i]) + h[i] >= (3 if z[i] == 7 else 2)]
        for i in donors:
            shared = sum(oxo[k] for k in nb[i] if z[k] == 6)
            transfer = {7: 0.10, 8: 0.055, 16: 0.065}[z[i]]
            if ar[i] and ar[j]:
                transfer *= 1.0 + 1.73 / oxo_share[j] ** 0.85
            transfer /= max(1, shared) * math.sqrt(len(donors))
            for k in sinks:
                amount = transfer * (1.0 if z[k] == 8 else 0.72)
                shift[k] -= amount
                shift[i] += amount
        for a in nb[j]:
            if z[a] != 6 or bond[j, a] != 2 or ar[a]:
                continue
            for b in nb[a]:
                if z[b] != 6 or bond[a, b] != 4:
                    continue
                alkyl = sum(z[l] == 6 and l != a for l in nb[b])
                rigid = int(m.GetBondBetweenAtoms(j, a).IsInRing())
                amount = (0.085 + 0.018 * alkyl + 0.035 * rigid)
                amount /= 1.0 + len(donors)
                for k in sinks:
                    shift[k] -= amount
                    shift[b] += amount
    return shift

def _charges(m, atoms, z, h, dist, shift):
    n = len(atoms)
    rdPartialCharges.ComputeGasteigerCharges(m, 12, False)
    q = np.array([a.GetDoubleProp('_GasteigerCharge') for a in atoms])
    t = np.array([a.GetDoubleProp('_GasteigerHCharge') for a in atoms])
    q = np.clip(np.nan_to_num(q), -1.0, 1.0)
    t = np.clip(np.nan_to_num(t), -1.0, 1.0)
    u = t / np.maximum(1, h)
    ix = np.concatenate((np.arange(n), np.repeat(np.arange(n), h)))
    c = np.concatenate((q, np.repeat(u, h)))
    is_h = np.zeros(len(ix))
    is_h[n:] = 1.0
    k = is_h[:, None] + is_h[None, :]
    d = dist[ix[:, None], ix[None, :]] + k
    np.fill_diagonal(d, 0.0)
    d = np.minimum(d, 60.0)
    r2 = np.maximum(0.0, 1.9 * d + 0.31 * d * d - 1.03 * k)
    radii = {6: 1.76, 7: 1.59, 8: 1.47, 9: 1.48, 16: 1.83,
             15: 1.85, 17: 1.81, 35: 1.94, 53: 2.10}
    r = np.array([radii.get(e, 1.75) for e in z])
    r += 0.065 * np.maximum(0, np.sum(dist == 1, axis=1) - 1)
    r = np.concatenate((r, np.full(len(ix) - n, 1.13)))
    rr = r[:, None] * r[None, :]
    invf = 1.0 / np.sqrt(r2 + rr * np.exp(-r2 / (4.0 * rr)))
    gb = float(c @ (invf @ c))
    p = q + t
    g = float(p @ (np.exp(-np.minimum(dist, 60) / 1.8) @ p))
    prior = -166.03 * (1.0 - 1.0 / 78.4) * float(shift @ (invf[:n, :n] @ shift))
    return q, u, t, gb, g, prior

def _features(smiles):
    m = Chem.MolFromSmiles(smiles)
    atoms = list(m.GetAtoms())
    n = len(atoms)
    z = [a.GetAtomicNum() for a in atoms]
    h = np.array([a.GetTotalNumHs() for a in atoms], dtype=int)
    ar = [int(a.GetIsAromatic()) for a in atoms]
    ring = [int(a.IsInRing()) for a in atoms]
    fc = [a.GetFormalCharge() for a in atoms]
    hy = [int(a.GetHybridization()) for a in atoms]
    nb = [[] for i in range(n)]
    bond = {}
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        v = int(round(2 * b.GetBondTypeAsDouble()))
        nb[i].append(j)
        nb[j].append(i)
        bond[i, j] = bond[j, i] = v
    deg = [len(j) for j in nb]
    dist = Chem.GetDistanceMatrix(m)
    oxo = [sum(z[j] in (8, 16) and bond[i, j] == 4
               for j in nb[i]) for i in range(n)]
    shift = _resonance(m, z, h, ar, nb, bond, oxo)
    q, u, t, gb, g, prior = _charges(m, atoms, z, h, dist, shift)
    cr = rd._CalcCrippenContribs(m)
    lp, mr = rd.CalcCrippenDescriptors(m)
    area = rd.CalcLabuteASA(m)
    psa = rd.CalcTPSA(m)
    hba = rd.CalcNumHBA(m)
    hbd = rd.CalcNumHBD(m)
    rot = rd.CalcNumRotatableBonds(m)
    rings = rd.CalcNumRings(m)
    hal = (9, 17, 35, 53)
    polar = (7, 8, 15, 16)
    nhal = sum(e in hal for e in z)
    npol = sum(e in polar for e in z)
    narc = sum(ar)
    nc = z.count(6)
    pi = [int(ar[i] or hy[i] in (2, 3)) for i in range(n)]
    nitro = [z[i] == 7 and fc[i] > 0 and
             sum(z[j] == 8 for j in nb[i]) >= 2 for i in range(n)]
    typ = [(z[i], ar[i], int(h[i]), fc[i], hy[i]) for i in range(n)]
    simple = [(z[i], ar[i], pi[i]) for i in range(n)]
    lin = {}
    env = {}

    def add(key, value):
        if value:
            lin[key] = lin.get(key, 0.0) + float(value)

    def sub(key, value):
        if value:
            env[key] = env.get(key, 0.0) + float(value)

    add('bias', 3.5)
    add('size', 0.22 * n)
    add('root', 0.67 * math.sqrt(n))
    add('hydrogen', 0.085 * sum(h))
    add('carbon', 0.28 * nc)
    add('aromatic', 0.36 * narc)
    add('aromaticring', 0.47 * rd.CalcNumAromaticRings(m))
    add('rings', 0.32 * rings)
    add('rotors', 0.15 * rot)
    add('halogen', 0.74 * nhal)
    add('polar', 0.92 * npol)
    add('logp', 0.67 * lp)
    add('mr', 0.065 * mr)
    add('area', 0.033 * area)
    add('tpsa', 0.044 * psa)
    add('hba', 0.87 * hba)
    add('hbd', 1.12 * hbd)
    add('gb', 48.0 * gb)
    add('charge_graph', 3.7 * g)
    add('charge_abs', 0.95 * np.sum(np.abs(q)))
    add('charge_sq', 3.8 * np.sum(q * q))
    add('hydrogen_charge', 3.1 * np.sum(t))
    add('hydrogen_charge_sq', 12.0 * np.dot(h, u * u))
    add('formal', 0.75 * sum(abs(v) for v in fc))
    add('nitro', 2.3 * sum(nitro))
    add('branch', 0.14 * sum(max(0, v - 2) for v in deg))
    add('cyclic', 0.105 * sum(ring))
    add('sp2', 0.29 * sum(hy[i] == 3 and not ar[i] and z[i] == 6
                         for i in range(n)))
    add('sp', 0.53 * sum(hy[i] == 2 and z[i] == 6 for i in range(n)))
    if n > 1:
        add('diameter', 0.106 * min(n, np.max(dist)))
        add('compactness', 0.31 * np.mean(np.minimum(n, dist)))
    roles = []
    acid, base, strong, shield, induct = np.zeros((5, n))
    scales = {6: 0.12, 7: 1.28, 8: 1.18, 9: 0.67,
              15: 1.55, 16: 1.33, 17: 0.58, 35: 0.74, 53: 1.05}
    for i in range(n):
        e = z[i]
        hood = nb[i]
        nh = int(h[i])
        heavy = [j for j in hood if z[j] != 6]
        nar = sum(ar[j] for j in hood)
        npi = sum(pi[j] for j in hood)
        acyl = [j for j in hood if oxo[j] and z[j] in (6, 15, 16) and
                (bond[i, j] == 2 or
                 (e == 7 and bond[i, j] == 3 and deg[i] + nh >= 3))]
        double = [j for j in hood if bond[i, j] == 4]
        has_nitro = any(nitro[j] for j in hood)
        role = str(e)
        a = b = 0.0
        if e == 8:
            if has_nitro:
                role, b = 'nitroO', 0.32
            elif ar[i]:
                role, b = 'furanO', 0.36
            elif double:
                j = double[0]
                other = [k for k in nb[j] if k != i]
                if z[j] == 6:
                    n_att = sum(z[k] == 7 for k in other)
                    oc = sum(z[k] == 8 for k in other)
                    if n_att:
                        role, b = 'amideO', 1.54
                        shared = sum(z[k] == 7 and any(
                            l != j and oxo[l] and z[l] == 6 for l in nb[k])
                            for k in other)
                        b -= 0.22 * shared
                        add('shared_amide', 0.64 * shared)
                        add('urea', 0.77 * max(0, n_att - 1))
                    elif oc:
                        isacid = any(z[k] == 8 and h[k] for k in other)
                        role = 'acidO' if isacid else 'esterO'
                        b = 0.75 if isacid else 0.87
                    elif h[j]:
                        role, b = 'aldehydeO', 0.89
                    else:
                        role, b = 'ketoneO', 1.0
                    add('carbonyl', 1.04)
                    add('carbonyl_conj', 0.47 * sum(pi[k] for k in other))
                    add('carbonyl_n', 0.96 * n_att)
                    add('carbonyl_o', 0.64 * oc)
                elif z[j] == 15:
                    role, b = 'phosphorylO', 1.53
                elif z[j] == 16:
                    role = 'sulfonylO' if oxo[j] > 1 else 'sulfoxideO'
                    b = 1.02 if oxo[j] > 1 else 1.45
                else:
                    role, b = 'doubleO', 0.8
                add('double_oxygen', 0.78)
                strong[i] = 1.0
            elif nh:
                if acyl:
                    role, a, b = 'acidOH', 1.32, 0.12
                elif nar:
                    role, a, b = 'phenol', 1.19, 0.53
                else:
                    role, a, b = 'alcohol', 1.0, 0.79
                add('hydroxyl', 1.12)
                add('oh_substitution', 0.24 * sum(deg[j] - 1 for j in hood))
            elif acyl:
                role, b = 'esterSingleO', 0.35
                if any(z[j] in (15, 16) for j in acyl):
                    role = 'heteroesterO'
            elif nar:
                role, b = 'arylEther', 0.61
            else:
                role, b = 'ether', 0.78
            if not nh and not double and not ar[i] and not has_nitro:
                add('singleO', 0.84)
        elif e == 7:
            if nitro[i]:
                role = 'nitroN'
            elif acyl:
                role = 'amideN'
                a = 0.91 if nh == 1 else (1.17 if nh > 1 else 0.0)
                add('amidic_n', 0.91)
                add('amidic_h', 0.5 * nh)
                if any(z[j] in (15, 16) for j in acyl):
                    role = 'sulfonamideN'
                add(('amide_environment', len(acyl), nh), 0.43)
            elif ar[i]:
                if nh or deg[i] >= 3:
                    role = 'pyrroleN'
                    a = 1.0 if nh else 0.0
                else:
                    role, b = 'pyridineN', 0.98
                    strong[i] = 1.0
            elif hy[i] == 2:
                role, b = 'nitrile', 0.77
                strong[i] = 1.0
            elif double:
                role, b = 'imine', 0.94
                a = 0.76 if nh else 0.0
            elif nar:
                role, b = 'aniline', 0.67
                a = 0.77 if nh else 0.0
            else:
                role, b = 'amine', 1.13
                a = 0.64 if nh else 0.0
            if fc[i] > 0:
                b = 0.0
            add('nh', 0.66 * nh)
            add(('nitrogen_h', nh), 0.62)
        elif e == 16:
            if oxo[i]:
                role = 'sulfone' if oxo[i] > 1 else 'sulfoxide'
            elif ar[i]:
                role, b = 'thiophene', 0.13
            elif double:
                role, b = 'thione', 0.46
            elif nh:
                role, a, b = 'thiol', 0.37, 0.2
            else:
                role, b = 'sulfide', 0.36
        elif e == 15:
            role = 'phosphorus'
            add('phosphorus_oxo', 1.22 * oxo[i])
        elif e in hal:
            role = 'halogen'
            if hood:
                j = hood[0]
                same = sum(z[k] in hal for k in nb[j]) - 1
                add('halo_ar', 0.44 * ar[j])
                add(('halo_ar_elem', e), 0.35 * ar[j])
                add('halo_cluster', 0.33 * min(1, same))
                add(('halo_cluster_elem', e), 0.32 * min(1, same))
                add(('halo_parent', e, pi[j], min(2, same)), 0.28)
        elif e == 6:
            add(('carbon_h', ar[i], nh), 0.105)
            add('carbon_hcharge', 1.7 * t[i])
            add('carbon_q2', 2.4 * q[i] * q[i])
            add('carbon_hetero', 0.14 * min(1, len(heavy)))
            if len(heavy) >= 2:
                add('carbon_multihet', 0.28)
        if e in polar:
            add(('role', role), 1.03 if e in (7, 8) else 1.19)
            add(('role_h', role, nh), 0.41)
            add(('role_ar', role), 0.33 * nar)
            add(('role_ring', role), 0.23 * ring[i])
            add(('role_q', role), 1.24 * q[i])
            add(('role_hq', role), 1.65 * t[i])
            add('polar_pi', 0.36 * npi)
            add('polar_h', 0.52 * nh)
            add('polar_ar', 0.38 * ar[i])
            add('polar_neighborhood', 0.27 * len(heavy))
        add(('element', e), scales.get(e, 1.18))
        add(('charge', e), 1.34 * q[i])
        add(('atom', typ[i]), 0.13 if e == 6 else 0.34)
        add(('crippen', round(cr[i][0], 5), round(cr[i][1], 4)),
            0.13 if e == 6 else 0.28)
        acid[i], base[i] = a, b
        roles.append(role)
        n2 = np.sum(dist[i] == 2)
        n3 = np.sum(dist[i] == 3)
        shield[i] = 0.39 * max(0, deg[i] - 1) + 0.15 * n2 + 0.055 * n3
        for j in range(n):
            if i == j or dist[i, j] > 4:
                continue
            w = {9: 1.0, 17: 0.68, 35: 0.55, 53: 0.42,
                 8: 0.72, 7: 0.38, 16: 0.28}.get(z[j], 0.0)
            induct[i] += w * (0.44 ** (dist[i, j] - 1))
        weight = 0.68 if e == 6 else (1.15 if e in hal else 1.62)
        neighbors = tuple(sorted((bond[i, j], typ[j]) for j in hood))
        coarse = tuple(sorted((bond[i, j], simple[j]) for j in hood))
        sub(('type', typ[i]), 0.76 * weight)
        sub(('coarse', simple[i], coarse), 0.94 * weight)
        sub(('local', typ[i], neighbors), 1.15 * weight)
        second = tuple(sorted((bond[i, j], typ[j],
                               tuple(sorted((bond[j, k], simple[k])
                                            for k in nb[j] if k != i)))
                              for j in hood))
        sub(('second', typ[i], second), 0.79 * weight)
        for j in hood:
            if i < j:
                ends = tuple(sorted((typ[i], typ[j])))
                sub(('edge', bond[i, j], ends), 0.92)
                add(('bond', bond[i, j],
                     tuple(sorted((simple[i], simple[j])))), 0.18)
            for k in hood:
                if j < k:
                    ends = tuple(sorted(((bond[i, j], simple[j]),
                                         (bond[i, k], simple[k]))))
                    sub(('path', typ[i], ends), 0.71)
    sa, sb = float(np.sum(acid)), float(np.sum(base))
    sc = sa + sb
    add('donor_strength', 2.65 * sa)
    add('acceptor_strength', 3.04 * sb)
    add('strong_acceptor', 0.85 * np.sum(strong))
    add('donor_saturation', 1.43 * sa / (1.0 + 0.12 * sc))
    add('acceptor_saturation', 1.54 * sb / (1.0 + 0.12 * sc))
    add('polar_saturation', 1.17 * math.log1p(sc))
    add('donor_shielding', 0.57 * np.dot(acid, shield))
    add('acceptor_shielding', 0.61 * np.dot(base, shield))
    add('donor_induction', 0.76 * np.dot(acid, induct))
    add('acceptor_induction', 0.74 * np.dot(base, induct))
    add('acceptor_charge', 2.36 * np.dot(base, q))
    add('donor_charge', 4.25 * np.dot(acid, u))
    add('donor_charge2', 9.3 * np.dot(acid, u * u))
    add('nonpolar_area', 0.027 * (area - psa))
    add('polar_density', 0.85 * sc / math.sqrt(n))
    add('polar_fraction', 0.60 * npol / math.sqrt(n))
    im, rigid_im, near, competition, walls, anchors, flank = np.zeros((7, n))
    contacts = []
    for i in range(n):
        if z[i] == 7 and not nitro[i]:
            prox = [math.exp(-0.25 * max(0, dist[i, j] - 2))
                    for j in range(n)
                    if z[j] == 8 and roles[j] != 'nitroO']
            if prox:
                add('mixed_contact', 0.79 * max(prox))
                add('mixed_density', 0.46 * math.log1p(sum(prox)))
                add(('mixed_role', roles[i]), 0.35 * max(prox))
        for j in range(i):
            d = int(dist[i, j])
            if d > 7:
                continue
            if z[i] != 6 and z[j] != 6:
                pair = tuple(sorted((z[i], z[j])))
                sub(('pair', pair, d), 0.74 / math.sqrt(d))
                add(('pair', pair, min(d, 5)), 0.18 / math.sqrt(d))
                if z[i] in polar and z[j] in polar:
                    sub(('roles', tuple(sorted((roles[i], roles[j]))), d),
                        0.84 / math.sqrt(d))
                    near[i] += math.exp(-0.48 * d)
                    near[j] += math.exp(-0.48 * d)
            if d < 3 or d > 6:
                continue
            ai = acid[i] * base[j]
            aj = acid[j] * base[i]
            if d != 3 and ai + aj <= 0.0:
                continue
            path = Chem.GetShortestPath(m, i, j)
            if d == 3:
                k, l = path[1], path[2]
                if bond[k, l] == 3:
                    for r, s, v, c in (path, path[::-1]):
                        if bond[r, s] == 4 and bond[v, c] == 2:
                            bulk = 0.7 if ar[c] else 0.5 + 0.25 * min(deg[c], 3)
                            flank[r] += {9: 0.45, 17: 0.8, 35: 1.1,
                                         53: 1.3}.get(z[c], bulk)
                    if bond[i, k] == bond[l, j] == 2:
                        for r, c in ((i, j), (j, i)):
                            bulk = 0.65 + 0.15 * min(3, deg[c])
                            walls[r] += 0.45 if z[c] == 9 else bulk
                            anchors[r] += min(1.0, base[c])
                        if ai + aj > 0:
                            contacts.append((i, j, min(1.0, ai + aj)))
            if ai + aj <= 0.0:
                continue
            if any(bond[k, l] == 3 and bond[l, p] == 3
                   for k, l, p in zip(path, path[1:], path[2:])):
                continue
            locked = all(pi[k] or ring[k] for k in path[1:-1])
            if not locked and acid[i] > 0 and acid[j] > 0:
                flexibility = any(
                    bond[k, l] == 2 and
                    not m.GetBondBetweenAtoms(k, l).IsInRing()
                    for k, l in zip(path[1:-2], path[2:-1]))
                if flexibility:
                    w = (7 - d) * 0.25
                    competition[i] += w * min(1.0, acid[j])
                    competition[j] += w * min(1.0, acid[i])
            if d > 5:
                continue
            w = {3: 0.65, 4: 1.0, 5: 0.63}[d]
            im[i] = max(im[i], w * ai)
            im[j] = max(im[j], w * aj)
            if locked:
                rigid_im[i] = max(rigid_im[i], w * ai)
                rigid_im[j] = max(rigid_im[j], w * aj)
    add('internal_hbond', 0.76 * np.sum(im))
    add('rigid_internal_hbond', 1.55 * np.sum(rigid_im))
    near = np.minimum(near, 1.6)
    add('polar_crowding', 0.46 * np.dot(acid + base, near))
    add('donor_crowding', 0.43 * np.dot(acid, near))
    add('acceptor_crowding', 0.34 * np.dot(base, near))
    burden = np.dot(np.minimum(acid, 1.0), np.maximum(competition - 1, 0) ** 2)
    cover = np.dot(np.minimum(acid, 1.0),
                   np.maximum(walls - 0.70, 0.0) * (0.25 + anchors))
    blocked = np.clip(walls - 0.8, 0.0, 1.25)
    mutual = sum(w * blocked[i] * blocked[j] for i, j, w in contacts)
    screen = np.dot(np.minimum(base, 1.0), np.maximum(flank - 1.5, 0) ** 2)
    crowd = 0.04 * burden + 0.46 * cover + 1.2 * mutual + 1.15 * screen
    exposure = 1.0 / (1.0 + crowd / max(1, npol))
    if exposure < 1.0:
        lin = {k: v if k == 'bias' else exposure * v for k, v in lin.items()}
        env = {k: exposure * v for k, v in env.items()}
    dense = np.array([
        n / 8.0, nc / 9.0, narc / 6.5, z.count(7) / 2.4,
        z.count(8) / 2.8, nhal / 3.1, z.count(9) / 3.5,
        z.count(16) / 2.0, z.count(15) / 1.8,
        rings / 2.7, rot / 4.8, lp / 2.35, mr / 32.0,
        psa / 47.0, sa * exposure / 1.56, sb * exposure / 1.92,
        hbd / 2.1, hba / 3.1, np.sum(strong) / 1.85, gb * 7.4,
        np.sum(np.abs(q)) / 2.3, np.sum(rigid_im) / 1.5,
        np.dot(base, shield) / 2.3
    ], dtype=float)
    amp = 0.67 + 0.245 * math.sqrt(npol) + 0.062 * math.sqrt(nhal)
    noise = 0.205 + 0.062 * math.sqrt(npol) + 0.0055 * n
    return lin, env, dense, amp, noise, prior

def _sparse(rows, kind, vocab=None):
    learn = vocab is None
    if learn:
        vocab = {}
    data, indices, indptr, norms = [], [], [0], []
    for row in rows:
        norm = 0.0
        for key, v in row[kind].items():
            norm += v * v
            name = str(key)
            j = vocab.get(name)
            if j is None and learn:
                j = len(vocab)
                vocab[name] = j
            if j is not None:
                indices.append(j)
                data.append(v)
        indptr.append(len(data))
        norms.append(norm)
    matrix = csr_matrix((np.asarray(data, dtype=float),
                         np.asarray(indices, dtype=np.int32),
                         np.asarray(indptr, dtype=np.int32)),
                        shape=(len(rows), len(vocab)))
    matrix.sort_indices()
    return matrix, vocab, np.array(norms, dtype=float)

def _save(matrix, vocab):
    return (vocab, matrix.data.copy(), matrix.indices.copy(),
            matrix.indptr.copy())

def _load(saved):
    vocab, data, indices, indptr = saved
    return csr_matrix((data, indices, indptr),
                      shape=(len(indptr) - 1, len(vocab)))

def _kernel(l1, e1, d1, a1, s1, l2, e2, d2, a2, s2):
    k = (l1 @ l2.T).toarray()
    overlap = (e1 @ e2.T).toarray()
    k += 0.0135 * overlap
    tan = overlap / np.maximum(1.e-12, s1[:, None] + s2[None, :] - overlap)
    radial = np.exp(-0.5 * cdist(d1, d2, metric='sqeuclidean'))
    amp = a1[:, None] * a2[None, :]
    k += amp * (0.39 * tan + 0.15 * tan * tan + 0.34 * radial)
    return k

def fit(x, y):
    y = np.asarray(y, dtype=float).reshape(-1)
    order = sorted(range(len(x)), key=lambda i: (x[i], float(y[i])))
    rows = [_features(x[i]) for i in order]
    target = y[order] - np.array([r[5] for r in rows])
    l, lv, unused = _sparse(rows, 0)
    e, ev, s = _sparse(rows, 1)
    d = np.stack([r[2] for r in rows])
    a = np.array([r[3] for r in rows])
    noise = np.array([r[4] for r in rows])
    k = _kernel(l, e, d, a, s, l, e, d, a, s)
    k.flat[::len(rows) + 1] += noise * noise + 1.e-8
    alpha = cho_solve(cho_factor(k, lower=True, check_finite=False),
                      target, check_finite=False)
    state = (_save(l, lv), _save(e, ev), d, a, s, alpha)
    return state, int(alpha.size), len(set(x))

def predict(state, x):
    if len(x) == 0:
        return np.empty(0, dtype=float)
    ls, es, d, a, s, alpha = state
    rows = [_features(smiles) for smiles in x]
    lq, unused, unused_norm = _sparse(rows, 0, ls[0])
    eq, unused, sq = _sparse(rows, 1, es[0])
    dq = np.stack([r[2] for r in rows])
    aq = np.array([r[3] for r in rows])
    prior = np.array([r[5] for r in rows])
    k = _kernel(lq, eq, dq, aq, sq, _load(ls), _load(es), d, a, s)
    return np.asarray(k @ alpha + prior, dtype=float).reshape(-1)
