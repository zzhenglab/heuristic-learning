import math
from collections import defaultdict
from itertools import groupby
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import rdPartialCharges

def _describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    atoms = list(mol.GetAtoms())
    n = len(atoms)
    ix = range(n)
    el = [a.GetSymbol() for a in atoms]
    h = [a.GetTotalNumHs() for a in atoms]
    ar = [int(a.GetIsAromatic()) for a in atoms]
    ring = [int(a.IsInRing()) for a in atoms]
    formal = [a.GetFormalCharge() for a in atoms]
    cycles = mol.GetRingInfo().AtomRings()
    planar = [set(c) for c in cycles if all(ar[k] for k in c)]
    nb = [{} for i in ix]
    conj = [set() for i in ix]
    flex = [set() for i in ix]
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        t = int(round(2 * bond.GetBondTypeAsDouble()))
        nb[i][j] = nb[j][i] = t
        if bond.GetIsConjugated():
            conj[i].add(j)
            conj[j].add(i)
        elif t == 2 and not bond.IsInRing():
            flex[i].add(j)
            flex[j].add(i)
    dist = Chem.GetDistanceMatrix(mol)
    deg = [len(a) for a in nb]
    hal = ('F', 'Cl', 'Br', 'I')
    polar = ('N', 'O', 'S', 'P')
    ox = [[j for j, t in nb[i].items()
           if el[j] == 'O' and (t == 4 or formal[j] < 0)]
          for i in ix]
    acyl = [''] * n
    for i in ix:
        if el[i] != 'C' or not ox[i]:
            continue
        near = [j for j in nb[i] if j not in ox[i]]
        oo = [j for j in near if el[j] == 'O']
        if any(el[j] == 'N' for j in near):
            acyl[i] = 'amide'
        elif oo:
            acyl[i] = 'acid' if any(h[j] for j in oo) else 'ester'
        else:
            acyl[i] = 'aldehyde' if h[i] else 'ketone'

    role = [''] * n
    donor = np.zeros(n)
    base = np.zeros(n)
    dip = np.zeros(n)
    for i in ix:
        e = el[i]
        near = list(nb[i])
        attached_ar = any(ar[j] for j in near)
        ac = [j for j in near if acyl[j]]
        sp = [j for j in near if el[j] in ('S', 'P') and ox[j]]
        multi = [j for j in near if nb[i][j] == 4]
        triple = 6 in nb[i].values()
        d, b, p = 0., 0., 0.
        r = e
        if e == 'C':
            if acyl[i]:
                r, p = 'CO', .09 * ar[i]
            elif ar[i]:
                r, p = 'Car', .085
            elif triple:
                r = 'Csp'
                if any(el[j] == 'C' and nb[i][j] == 6 for j in near):
                    p = .15
                    d = .10 if h[i] else 0.
            elif multi:
                r = 'Cvin'
                if any(el[j] == 'C' for j in multi):
                    p = .09
            else:
                r = 'Calk'
        elif e == 'O':
            if ac:
                j = ac[0]
                if i in ox[j]:
                    r = 'O=' + acyl[j]
                    if acyl[j] == 'amide':
                        b, p = .70, .85
                    elif acyl[j] in ('acid', 'ester'):
                        b, p = .40, .57
                    else:
                        b, p = .50, .67
                    if ar[j]:
                        b += .10
                        p += .17
                elif h[i]:
                    r, d, b, p = 'Oacid', .65, .03, .07
                else:
                    r, b, p = 'Oester', .07, .06
            elif sp:
                j = sp[0]
                if i in ox[j]:
                    r = 'O=' + el[j]
                    if el[j] == 'P':
                        b, p = .90, 1.05
                    elif len(ox[j]) > 1:
                        b, p = .38, .63
                    else:
                        b, p = .87, 1.12
                elif h[i]:
                    r, d, b, p = 'OacidSP', .65, .05, .12
                else:
                    r, b, p = 'OlinkSP', .07, .08
            elif any(el[j] == 'N' and formal[j] > 0 for j in near):
                r, b, p = 'Onitro', .15, .12
            elif any(el[j] == 'P' for j in near):
                r, b, p = 'OlinkP', .10, .12
            elif h[i]:
                if attached_ar:
                    r, d, b, p = 'Ophenol', .60, .30, .45
                else:
                    r, d, b, p = 'Oalcohol', .38, .49, .42
            elif ar[i]:
                r, b, p = 'Oar', .24, .17
            elif attached_ar:
                r, b, p = 'Oarylether', .34, .31
            elif multi:
                r, b, p = 'Odouble', .5, .65
            else:
                r, b, p = 'Oether', .46, .29
        elif e == 'N':
            if formal[i] > 0 and ox[i]:
                r, p = 'Nnitro', .72
            elif triple:
                r, b, p = 'Ncyano', .33, .82
            elif ac or sp:
                r = 'Namide' if ac else 'Nsulfonamide'
                d = (.44 if h[i] > 1 else .32) if h[i] else 0.
                if sp and h[i]:
                    d += .12
                p = .07 + .09 * ar[i]
            elif ar[i]:
                if h[i] or deg[i] == 3:
                    r, d, p = 'Npyrrole', .45 * min(h[i], 1), .22
                else:
                    r, b, p = 'Npyridine', .50, .36
            elif multi:
                r, b, p = 'Nimine', .45, .51
                d = .25 if h[i] else 0.
            elif attached_ar:
                r, b, p = 'Naniline', .37, .43
                d = .25 if h[i] else 0.
            else:
                r, b, p = 'Namine', .66, .33
                d = (.20 if h[i] > 1 else .15) if h[i] else 0.
            if ar[i] and any(ar[j] and el[j] == 'N' for j in near):
                p += .10
        elif e == 'S':
            if ox[i]:
                r = 'Sox' + str(len(ox[i]))
            elif any(el[j] == 'P' for j in near):
                r, b, p = 'Sphos', .12, .16
            elif ar[i]:
                r, b, p = 'Sar', .13, .21
            elif h[i]:
                r, d, b, p = 'Sthiol', .12, .16, .30
            else:
                r, b, p = 'Ssulfide', .31, .36
        elif e == 'P':
            if ox[i]:
                r = 'Pox'
            else:
                r, b, p = 'Pother', .36, .60
        elif e in hal:
            p = {'F': .18, 'Cl': .32, 'Br': .36, 'I': .42}[e]
            if attached_ar:
                p *= .72
        role[i] = r
        donor[i], base[i], dip[i] = d, b, p

    competition = np.zeros(n)
    for i in ix:
        if not acyl[i]:
            continue
        providers = [j for j in nb[i] if j not in ox[i]
                     and el[j] in ('N', 'O', 'S')]
        if providers:
            share = sum(1. / sum(bool(acyl[k]) for k in nb[j])
                        for j in providers) / len(providers)
            for j in ox[i]:
                base[j] *= math.sqrt(share)
                dip[j] *= math.sqrt(share)
                competition[j] += 1. - share

    f = defaultdict(float)

    def add(value, *key):
        if value:
            f[str(key)] += float(value)

    source = {'Naniline': 1., 'Namine': .95, 'Npyrrole': .60,
              'Namide': .27, 'Ophenol': .55, 'Oarylether': .42,
              'Oether': .40, 'Oar': .30, 'Sar': .25}
    sink = {'O=amide': 1., 'O=ketone': 1., 'O=aldehyde': 1.,
            'O=ester': .65, 'O=acid': .65, 'Ncyano': .65,
            'Npyridine': .82, 'Nimine': .78, 'Onitro': .43}
    outgoing = np.zeros(n)
    incoming = np.zeros(n)
    bridges = []
    for i in ix:
        if role[i] not in source or not conj[i]:
            continue
        for j in ix:
            if role[j] not in sink or dist[i, j] not in (4, 6):
                continue
            path = Chem.GetShortestPath(mol, i, j)
            good = True
            for k, (a, b) in enumerate(zip(path, path[1:])):
                t = nb[a][b]
                if b not in conj[a]:
                    good = False
                if k % 2 == 0 and t not in (2, 3):
                    good = False
                if k % 2 == 1 and t not in (3, 4, 6):
                    if not (b == j and role[j] == 'Onitro'):
                        good = False
                if k and el[a] != 'C' and not ar[a] and formal[a] <= 0:
                    good = False
            if good:
                w = source[role[i]] * sink[role[j]]
                w *= 1. if len(path) == 5 else .75
                outgoing[i] += w
                incoming[j] += w
                separate = any(sum(a in c for a in path) >= 3
                               for c in planar)
                bridges.append((i, j, w if separate else .5 * w))
                add(.48 * w, 'conjugation', el[i], el[j])
                add(.32 * w, 'conjugated_length', len(path))
    for i in ix:
        u = min(1.4, outgoing[i])
        v = min(1.4, incoming[i])
        if donor[i] > 0.:
            donor[i] += .15 * u
        base[i] += .18 * v
        dip[i] += .38 * v
        add(.42 * u, 'polarized_source', role[i])
        add(.42 * v, 'polarized_sink', role[i])
    add(.70 * sum(incoming), 'conjugated_polarity')
    cooperative = 0.
    for i, j, w in bridges:
        coupling = min(1., w * w * donor[i] * base[j])
        cooperative += (1. - cooperative) * coupling

    for c in ix:
        if acyl[c] not in ('aldehyde', 'ketone'):
            continue
        for a in nb[c]:
            if role[a] != 'Cvin' or a not in conj[c]:
                continue
            for b, t in nb[a].items():
                if t != 4 or role[b] != 'Cvin':
                    continue
                sigma = sum(h[k] for k in nb[b] if role[k] == 'Calk')
                fixed = any(c in s and a in s and b in s for s in cycles)
                w = (1. if fixed else .65) * (1. + sigma) / 6.
                for j in ox[c]:
                    base[j] += .10 * w
                    dip[j] += .20 * w
                cooperative += (1. - cooperative) * .24 * w
                add(.45 * w, 'enone')

    q = np.zeros(n)
    qh = np.zeros(n)
    rdPartialCharges.ComputeGasteigerCharges(mol)
    for i, a in enumerate(atoms):
        u = float(a.GetProp('_GasteigerCharge'))
        v = float(a.GetProp('_GasteigerHCharge'))
        if math.isfinite(u) and math.isfinite(v):
            q[i], qh[i] = u, v
    net = q + qh
    net -= np.mean(net)
    coarse = []
    fine = []
    for i in ix:
        e = el[i]
        if e == 'C':
            a = role[i]
        elif e in hal:
            a = 'X'
        else:
            a = e + str(int(h[i] > 0)) + str(ar[i])
        coarse.append(a)
        fine.append((role[i], h[i], deg[i], ar[i], ring[i], formal[i]))

    first = []
    for i in ix:
        first.append((fine[i], tuple(sorted(
            (t, coarse[j], deg[j]) for j, t in nb[i].items()))))

    strength = base + .8 * donor
    occupied = np.zeros(n)
    contacts = np.zeros(n)
    flanked = np.zeros(n)
    total_hal = 0
    hal_c = 0
    for i in ix:
        e = el[i]
        r = role[i]
        pol = e in polar
        carbon = e == 'C'
        x = e in hal
        if x:
            total_hal += 1
        n_x = sum(el[j] in hal for j in nb[i])
        if carbon and n_x:
            hal_c += 1
        add(.26 if carbon else .85 if x else 1.18, 'element', e)
        add(.23 if carbon else .37 if x else .90, 'role', r)
        add(.105 if carbon else .27 if x else .44, 'hydrogen', r, h[i])
        add(.085 if carbon else .25, 'atom', fine[i])
        add(.09 if carbon else .22, 'ring', r, ring[i])
        add(.18 if carbon else .45, 'aromatic', e, ar[i])
        add(.55 * formal[i], 'formal', e)
        if acyl[i]:
            add(.52, 'acyl', acyl[i])
        if n_x:
            add(.32, 'halogenation', r, n_x)
            add(.21, 'halogenH', n_x, h[i])
        if pol:
            add(.40, 'heteroH', e, h[i])
            add(.25, 'heterodeg', e, deg[i])
            add(.38, 'aromatic_neighbor', r, int(any(ar[j] for j in nb[i])))
            add(.70 * donor[i], 'donor_type', e)
            add(.80 * base[i], 'base_type', e)
            add(1.8 * q[i], 'qtype', e)
            add(1.2 * net[i], 'nettype', r)
            if h[i]:
                add(3.5 * (qh[i] / h[i] - .18), 'hydrogen_q', e)
        elif carbon:
            add(.85 * net[i], 'carbon_q', r)
        else:
            add(1.2 * q[i], 'other_q', e)
        env = tuple(sorted((t, el[j]) for j, t in nb[i].items()))
        env2 = tuple(sorted((t, role[j]) for j, t in nb[i].items()))
        add(.13 if carbon else .34, 'neighbors', r, env)
        add(.11 if carbon else .26, 'chem_neighbors', r, env2)
        add(.095 if carbon else .22, 'local', first[i])
        second = tuple(sorted((t, first[j]) for j, t in nb[i].items()))
        add(.067 if carbon else .155, 'outer', fine[i], second)
        for j, t in nb[i].items():
            if j > i:
                simple = tuple(sorted((e, el[j])))
                kinds = tuple(sorted((r, role[j])))
                both_c = carbon and el[j] == 'C'
                add(.095 if both_c else .31, 'bond', simple, t)
                add(.082 if both_c else .225, 'role_bond', kinds, t)
                add(.06 if both_c else .14, 'fine_bond',
                    tuple(sorted((fine[i], fine[j]))), t)
            if pol or x:
                add(.20, 'neighbor_degree', r, role[j], deg[j])
                add(.14, 'neighbor_h', r, el[j], h[j])
                add(.115, 'neighbor_ring', r, ar[j], ring[j])
            for k, t2 in nb[j].items():
                if k <= i:
                    continue
                ends = tuple(sorted(((coarse[i], t), (coarse[k], t2))))
                carbons = carbon and el[j] == 'C' and el[k] == 'C'
                add(.048 if carbons else .145, 'path', ends, role[j])
                if not carbons:
                    ends2 = tuple(sorted(((r, t), (role[k], t2))))
                    add(.102, 'path_role', ends2, role[j])
        if strength[i] > .01:
            at2 = [j for j in ix if dist[i, j] == 2]
            at3 = [j for j in ix if dist[i, j] == 3]
            crowd = max(deg[i] - 1, 0) + .63 * len(at2) + .24 * len(at3)
            occupied[i] = crowd
            add(.165 * crowd, 'crowding', r)
            add(.12 * strength[i] * len(at2), 'shell2', e)
            add(.08 * strength[i] * len(at3), 'shell3', e)
            add(.21, 'shell2_count', r, min(len(at2), 5))
            withdrawing = sum(el[j] in hal or bool(acyl[j]) or
                              formal[j] > 0 for j in at2)
            add(.30 * withdrawing, 'inductive', r)
            add(.40 * donor[i] * withdrawing, 'donor_inductive')
            for j in at2:
                if el[j] != 'C':
                    add(.16, 'hetero_shell', r, el[j])
            if not ring[i]:
                for k in at3:
                    if role[k] == 'Calk' and not ring[k]:
                        path = Chem.GetShortestPath(mol, i, k)
                        if ring[path[1]] and ring[path[2]]:
                            arms = sum(el[a] == 'C' and a != path[2]
                                       for a in nb[k])
                            competition[i] += (arms / (1. + arms)) ** 2
            if not ar[i] and any(ar[j] for j in nb[i]):
                ortho = sum(not ar[j] for j in at3
                            if any(ar[k] and dist[i, k] == 2 for k in nb[j]))
                flanked[i] = float(ortho >= 2)
                add(.32 * ortho, 'ortho', r)
                add(.48 * donor[i] * ortho, 'ortho_donor')
                add(.38 * base[i] * ortho, 'ortho_base')

    pairs = defaultdict(float)
    opportunity = np.zeros(n)
    for i in ix:
        if el[i] == 'C':
            continue
        for j in range(i):
            if el[j] == 'C':
                continue
            t = int(dist[i, j])
            if t > 12:
                continue
            ptype = tuple(sorted((el[i], el[j])))
            rtype = tuple(sorted((role[i], role[j])))
            group = min(t, 6)
            is_x = el[i] in hal or el[j] in hal
            both_x = el[i] in hal and el[j] in hal
            s = .15 if both_x else .21 if is_x else .34
            pairs[('distance', ptype, group, s)] += 1.
            pairs[('role_distance', rtype, group, .75 * s)] += 1.
            if t <= 5:
                pairs[('short', ptype, .72 * s)] += 1.
            if both_x:
                pairs[('xx', group, .19)] += 1.
            elif is_x:
                k = j if el[i] in hal else i
                if strength[k]:
                    pairs[('x_site', role[k], group, .20)] += 1.
                    add(.23 * donor[k] / max(t - 1, 1), 'x_donor')
            if not strength[i] or not strength[j]:
                continue
            wt = (.32, .32, .32, 1., .85, .55, .25)[group]
            ab = donor[i] * base[j] + donor[j] * base[i]
            aa = donor[i] * donor[j]
            bb = base[i] * base[j]
            blocked = rigid = False
            overlap = 0
            if t >= 3:
                path = Chem.GetShortestPath(mol, i, j)
                if t <= 6:
                    overlap = max([sum(k in c for k in path) for c in planar]
                                  + [0])
                    blocked = overlap >= 3
                    rigid = overlap == 2 or all(ring[k] for k in path[1:-1])
                    if blocked:
                        wt *= .15
                        pairs[('exposed_pair', ptype, .42)] += ab + .4 * bb
                if ab > 0. and not blocked:
                    torsions = sum(b in flex[a] for a, b in
                                   zip(path[1:-2], path[2:-1]))
                    chance = min(ab, 1./3.) * (1. - math.exp(-.5 * torsions))
                    if t <= 5 and overlap == 2 and not (ring[i] or ring[j]):
                        lock = min(1., 2. * math.sqrt(ab) / (t - 2))
                        chance = max(chance, lock)
                        for k in (i, j):
                            competition[k] += .25*ab + .65*lock*flanked[k]
                    for k in (i, j):
                        competition[k] += chance * opportunity[k]
                        opportunity[k] += chance
            contacts[i] += wt * strength[j]
            contacts[j] += wt * strength[i]
            pairs[('hb', group, .80)] += ab * (.20 if blocked else 1.)
            pairs[('dd', group, .63)] += aa
            pairs[('bb', group, .58)] += bb
            if 3 <= t <= 5 and ab > 0. and not blocked:
                pairs[('internal', t, int(rigid), 1.05)] += ab
                pairs[('internal_type', ptype, t, .65)] += ab
                if rigid:
                    add(.90 * ab, 'rigid_hbond')
    for key, v in pairs.items():
        add(key[-1] * math.sqrt(v), 'pair', key[:-1])

    logp, mr = rd.CalcCrippenDescriptors(mol)
    asa = rd.CalcLabuteASA(mol)
    psa = rd.CalcTPSA(mol)
    psa_sp = rd.CalcTPSA(mol, False, True)
    rot = rd.CalcNumRotatableBonds(mol)
    rings = rd.CalcNumRings(mol)
    arom = rd.CalcNumAromaticRings(mol)
    hba = rd.CalcNumHBA(mol)
    hbd = rd.CalcNumHBD(mol)
    branches = sum(max(0, x - 2) for x in deg)
    nar = sum(ar)
    no, nn = el.count('O'), el.count('N')
    ns = el.count('S') + el.count('P')
    na = sum(1 for i in ix if el[i] in polar and h[i])
    oh = sum(1 for i in ix if el[i] == 'O' and h[i])
    nh = sum(h[i] for i in ix if el[i] == 'N')
    D, B, S = sum(donor), sum(base), sum(dip)
    power = sum(strength)
    screen = contacts / (1. + contacts)
    qabs = np.abs(q).sum() + np.abs(qh).sum()
    q2 = q @ q + sum(qh[i] ** 2 / max(1, h[i]) for i in ix)
    hn = sum(qh[i] for i in ix if el[i] in polar)
    qpol = sum(abs(q[i]) for i in ix if el[i] in polar)
    moment = -float(net @ np.power(np.minimum(dist, 24.), 1.4) @ net)
    moment = math.sqrt(max(0., moment))
    global_values = (
        .85*logp, .070*mr, .025*asa, .054*psa,
        .033*psa_sp, .18*n, .12*sum(h), .16*rot,
        .29*rings, .46*arom, .16*branches, .12*nar,
        .86*hba, 1.18*hbd, .65*na, .42*nh, .76*oh,
        4.6*D, 5.0*B, 3.1*S,
        1.55*max(donor), 1.65*max(base), .80*max(dip),
        1.10*math.sqrt(D), 1.25*math.sqrt(B), 1.12*math.sqrt(S),
        max(0., power-.9), .85*max(0., D-.4), .8*max(0., B-.5),
        1.05*max(0, oh-1), .73*max(0, hbd-1),
        .57*max(0, hba-1), .52*max(0, no+nn-1),
        .40*(donor @ occupied), .36*(base @ occupied),
        1.85*(donor @ screen), 1.68*(base @ screen),
        .48*math.sqrt(total_hal), .55*hal_c,
        .56*max(0, total_hal-hal_c), .49*max(0, total_hal-1),
        1.02*qabs, 3.6*q2, 1.45*qpol, 3.5*hn,
        2.20*max(q), 2.20*min(q), 1.42*moment,
        1.75*(net @ net), .40*math.sqrt(n),
        .85*power/math.sqrt(n), .74*(D+B)*nar/n,
        .38*math.sqrt(max(0., D*B)),
        .48*sum(bool(x) for x in acyl),
        .42*role.count('Oether'), .30*role.count('Cvin')
    )
    for j, value in enumerate(global_values):
        add(value, 'global', j)
    for size in cycles:
        add(.20, 'ring_size', len(size))
        add(.19, 'ring_hetero', len(size),
            sum(el[j] != 'C' for j in size))
    z = [
        n/6., logp/2.3, mr/34., psa_sp/52.,
        rot/4.5, branches/4., (rings-arom)/1.8,
        nar/7., total_hal/3.2, no/2.6, nn/2.2,
        ns/1.7, D/.53, B/.76, S/1.12,
        hbd/1.8, hba/2.65, moment/.65, q2/.48, oh/1.8
    ]
    overlap = float(strength @ competition) / max(1., power)
    exposure = math.sqrt((1. + 2. * cooperative) / (1. + overlap))
    return {k: v * exposure for k, v in f.items()}, z

def _matrix(smiles, vocabulary):
    learning = vocabulary is None
    if learning:
        vocabulary = {}
    data, indices, ptr, z = [], [], [0], []
    for s in smiles:
        row, shape = _describe(s)
        z.append(shape)
        for k, v in sorted(row.items()):
            if learning and k not in vocabulary:
                vocabulary[k] = len(vocabulary)
            j = vocabulary.get(k)
            if j is not None and v:
                indices.append(j)
                data.append(v)
        ptr.append(len(data))
    x = sparse.csr_matrix(
        (np.asarray(data, dtype=float), np.asarray(indices, dtype=np.int32),
         np.asarray(ptr, dtype=np.int32)),
        shape=(len(smiles), len(vocabulary)))
    x.sort_indices()
    return x, np.asarray(z, dtype=float), vocabulary

def _kernel(x, z, train, shapes):
    g = (x @ train.T).toarray()
    g += .64 * np.exp(-.5 * cdist(z, shapes, 'sqeuclidean'))
    return g

def fit(x, y):
    rows = sorted((s, float(t)) for s, t in zip(x, y))
    smiles, targets, counts = [], [], []
    for s, group in groupby(rows, key=lambda a: a[0]):
        vals = [a[1] for a in group]
        smiles.append(s)
        targets.append(math.fsum(vals) / len(vals))
        counts.append(len(vals))
    train, shapes, vocab = _matrix(smiles, None)
    n = len(smiles)
    gram = _kernel(train, shapes, train, shapes)
    polar = np.minimum(1., 3. * shapes[:, 9:12].sum(axis=1))
    excess = np.maximum(0., shapes[:, 0] - 2.)
    variance = .12 + .18 * polar + .45 * excess ** 2
    gram.flat[::n + 1] += variance / np.asarray(counts, dtype=float)
    rhs = np.column_stack((np.asarray(targets), np.ones(n)))
    coef = solve(gram, rhs, assume_a='pos', check_finite=False)
    intercept = float(coef[:, 0].sum() / coef[:, 1].sum())
    alpha = coef[:, 0] - intercept * coef[:, 1]
    state = (vocab, train.data.copy(), train.indices.copy(),
             train.indptr.copy(), shapes, alpha, intercept)
    return state, n + 1, n

def predict(state, x):
    if not len(x):
        return np.empty(0, dtype=float)
    vocab, data, indices, ptr, shapes, alpha, intercept = state
    train = sparse.csr_matrix((data, indices, ptr),
                              shape=(len(alpha), len(vocab)))
    query, z, vocab = _matrix(x, vocab)
    return np.asarray(_kernel(query, z, train, shapes) @ alpha + intercept,
                      dtype=float)
