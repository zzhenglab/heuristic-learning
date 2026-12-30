import math
import re
from collections import Counter, defaultdict

_GROUPS = (
    "Li Na K Rb Cs", "Be Mg Ca Sr Ba",
    "Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
    "Ti Zr Hf", "V Nb Ta", "Cr Mo W", "Mn Tc Re", "Fe Ru Os",
    "Co Rh Ir", "Ni Pd Pt", "Cu Ag Au", "Zn Cd Hg", "Al Ga In",
    "Si Ge Sn", "P As Sb", "S Se Te", "F Cl Br I", "Th U Np Pu"
)
_G = {e: row.split()[0] for row in _GROUPS for e in row.split()}
_VAL = {e: v for v, row in (
    (1, "H Li Na K Rb Cs Ag Tl"),
    (2, "Be Mg Ca Sr Ba Zn Cd Hg Cu Ni Pd Pt Pb"),
    (3, "B Al Ga In Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Fe Co Cr Bi Au Rh"),
    (4, "C Si Ti Zr Hf Ge Sn Mn Ru Ir Th"),
    (5, "V Nb Ta P As Sb"), (6, "Mo W S Se Te U"),
    (-1, "F Cl Br I"), (-3, "N")
) for e in row.split()}

def _parse(s):
    stack = [Counter()]
    t = re.findall(r"[A-Z][a-z]?|\d+(?:\.\d*)?|\.\d+|[()\[\]{}]", s)
    i = 0
    while i < len(t):
        x = t[i]
        i += 1
        if x in ("(", "[", "{"):
            stack.append(Counter())
            continue
        if x in (")", "]", "}"):
            if len(stack) == 1:
                continue
            sub = stack.pop()
        elif "A" <= x[0] <= "Z":
            sub = {x: 1}
        else:
            continue
        v = 1.0
        if i < len(t) and t[i][0] in ".0123456789":
            v = float(t[i])
            i += 1
        for e in sub:
            stack[-1][e] += v * sub[e]
    while len(stack) > 1:
        sub = stack.pop()
        stack[-1].update(sub)
    return {e: v for e, v in stack[0].items() if v > 0}

def _group(e):
    return _G.get(e, e)

def _describe(formula):
    raw = _parse(formula)
    a = tuple(sorted(e for e in raw if e not in ("O", "H")))
    n = sum(raw[e] for e in a) or 1.0
    f = {e: raw[e] / n for e in a}
    g = {}
    gc = Counter()
    for e in a:
        h = _group(e)
        g[h] = g.get(h, 0.0) + f[e]
        gc[h] += 1
    gs = frozenset((h, i) for h in gc for i in range(gc[h]))
    o = raw.get("O", 0.0) / n
    k = "metal"
    if o:
        k = "oxide"
    else:
        for name, atoms in (
            ("chalc", ("S", "Se", "Te")),
            ("hal", ("F", "Cl", "Br", "I")),
            ("nit", ("N",)), ("pnict", ("P", "As")),
            ("carb", ("C",)), ("bor", ("B",))
        ):
            if any(e in raw for e in atoms):
                k = name
                break
    red = {}
    if o:
        delta = 2 * raw["O"] - raw.get("H", 0.0)
        delta -= sum(_VAL.get(e, 3) * raw[e] for e in a)
        for e in a:
            q = _VAL.get(e, 3) + delta / raw[e]
            if -3.1 <= q <= 8.1:
                red[e] = round(q * 2)
    sig = tuple(sorted(round(v, 3) for v in f.values()))
    return a, f, g, gs, o, k, red, sig

def _features(e, a, f, k, red, o):
    yield (e,), 0.22, 1
    yield (e, k), 1.55, 3
    if k != "oxide":
        yield (e, "noO"), 0.54, 4
    if e:
        if e in red:
            yield (e, "val", red[e]), 0.86, 9
        if o:
            yield (e, "ox", round(24 * o)), 0.54, 8
            yield (e, "site", round(24 * o), round(24 * f[e])), 0.67, 6
        if f[e] < 0.095:
            yield (e, k, "minor"), 0.82, 5
        elif f[e] > 0.57:
            yield (e, k, "major"), 0.42, 7
    for x in a:
        if x != e:
            yield (e, k, "with", x), 1.08, 8

def _keys(a, k, f, o, sig):
    for e in a:
        for h in sorted(set(_group(x) for x in a if x != e)):
            yield (k, e, h)
        if len(a) == 1:
            yield (k, e, "alone")
        else:
            yield (k, e, sig, round(o, 2), round(f[e], 3))

def fit(train):
    counts = defaultdict(Counter)
    index = defaultdict(list)
    systems = Counter()
    frames = defaultdict(set)
    rows = []
    atoms = {}
    must = {}
    freq = Counter()
    parsed = {}
    for formula, routes in sorted(train):
        a, f, g, gs, o, k, red, sig = _describe(formula)
        active = set(a)
        features = {e: tuple(key for key, w, s in _features(e, a, f, k, red, o))
                    for e in a + ("",)}
        rr = []
        for route in sorted(routes):
            r = tuple(sorted(set(p for p in route if p and p not in ("O2", "H2O"))))
            if not r:
                continue
            for p in r:
                if p not in atoms:
                    parsed[p] = _parse(p)
                    atoms[p] = frozenset(parsed[p]) - {"O", "H"}
                    must[p] = set(atoms[p])
                must[p].intersection_update(active)
                freq[p] += 1
            opts = {e: tuple(p for p in r if e in atoms[p]) for e in a}
            opts[""] = tuple(p for p in r if not (atoms[p] & active))
            rr.append(opts)
            for e, opt in opts.items():
                if opt or not e:
                    for key in features[e]:
                        counts[key][opt] += 1
        if rr:
            j = len(rows)
            rows.append((a, f, g, gs, o, k, sig, tuple(rr)))
            systems[k, a] += 1
            systems[k, sig, round(o, 3)] += 1
            for key in _keys(a, k, f, o, sig):
                index[key].append(j)
            if len(a) > 1:
                for e in a:
                    rem = tuple(x for x in a if x != e)
                    frames[k, rem, round(8*o), round(10*f[e])].add(e)
    subs = Counter()
    for key, es in frames.items():
        for x in sorted(es):
            for y in sorted(es):
                subs[key[0], x, y] += 1
    templates = defaultdict(dict)
    for p in sorted(parsed, key=lambda p: (freq[p], p)):
        d = parsed[p]
        for e in sorted(atoms[p]):
            shape = tuple(sorted(("*" if x == e else x, round(d[x] / d[e], 5))
                                 for x in d))
            templates[_group(e), shape][e] = p
    trans = {}
    for table in templates.values():
        for x, p in table.items():
            for y, q in table.items():
                if x != y:
                    trans[x, y, p] = q
    state = (dict(counts), dict(index), systems, rows, atoms, must, trans,
             parsed, subs)
    return state, 0, len(rows)

def _replace(opt, old, new, atoms, trans):
    out = []
    for p in opt:
        if old in atoms[p]:
            p = trans.get((old, new, p))
            if not p:
                return None
        out.append(p)
    return tuple(sorted(set(out)))

def _kernel(same, similar, mass, gm, od):
    cost = (3.55*(1-same) + 2.15*(1-similar) + 2.25*(1-mass)
            + 3.35*(1-gm) + 5.1*od)
    return 6.0 * math.exp(-cost) * (1 + 3*math.exp(-21*(1-gm+od)))

def predict(state, formula):
    counts, index, systems, rows, atoms, must, trans, parsed, subs = state
    a, f, g, gs, o, k, red, sig = _describe(formula)
    if not a:
        return []
    active = frozenset(a)
    valid = {p for p in atoms if must[p] <= active}
    roles = a + ("",)
    dist = {e: Counter() for e in roles}
    for e in roles:
        d = dist[e]
        prior = counts.get((e, k), {})
        np = sum(prior.values())
        for key, weight, smooth in _features(e, a, f, k, red, o):
            table = counts.get(key)
            if not table:
                continue
            nt = sum(table.values())
            scale = weight / (nt + smooth)
            if np and len(key) == 4 and key[2] == "with":
                overlap = sum(min(c / nt, prior.get(opt, 0) / np)
                              for opt, c in table.items())
                scale *= 1 + 1.8 * (1 - overlap) * nt / (nt + 15)
            for opt, c in table.items():
                if all(p in valid for p in opt):
                    if e or not any(atoms[p] & active for p in opt):
                        v = scale * c
                        if np and len(key) > 2:
                            expected = nt * prior.get(opt, 0) / np
                            v *= min(2.0, ((c + 2) / (expected + 2)) ** 0.36)
                        d[opt] += v

    ids = set()
    for key in _keys(a, k, f, o, sig):
        ids.update(index.get(key, ()))
    for e in a:
        ids.update(index.get((k, e, "alone"), ()))
    joint = defaultdict(Counter)
    n = len(a)
    rarity = 1 + 1.8 / (1 + math.sqrt(systems[k, sig, round(o, 3)]))
    for j in sorted(ids):
        b, bf, bg, bs, bo, bk, bsig, rr = rows[j]
        common = tuple(e for e in a if e in bf)
        m = len(b)
        factor = 2.0 / (n + m)
        same = len(common) * factor
        similar = len(gs & bs) * factor
        mass = sum(min(f[e], bf[e]) for e in common)
        gm = sum(min(v, bg.get(h, 0.0)) for h, v in g.items())
        od = abs(o - bo) / (0.55 + max(o, bo))
        w = _kernel(same, similar, mass, gm, od)
        old = new = None
        if n == m and len(common) == n - 1:
            x = min(z for z in b if z not in active)
            y = min(z for z in a if z not in bf)
            if gs == bs:
                old, new = x, y
            elif subs[k, x, y]:
                norm = math.sqrt((subs[k, x, x]+4)*(subs[k, y, y]+4))
                affinity = min(0.77, 2.3 * subs[k, x, y] / norm)
                aligned = mass + min(bf[x], f[y])
                alt = _kernel(same, 1.0, mass, aligned, od)
                w += affinity * max(0, alt-w)
        if sig == bsig and od < 0.012:
            w *= 1.36
            if all(abs(f[e] - bf[e]) < 0.002 for e in common):
                w += 2.0 * same ** 3
                if od < 0.001:
                    w *= rarity
        w /= math.sqrt(systems[bk, b]) * len(rr)
        if w < 0.002:
            continue
        local = {}
        for e in common:
            ratio = min(f[e], bf[e]) / max(f[e], bf[e])
            local[e] = w * (0.26 + 0.74 * math.sqrt(ratio))
            if f[e] < 0.15 and ratio > 0.965:
                local[e] *= 1.63
        for opts in rr:
            matched = {}
            for e in common:
                opt = opts[e]
                if not opt:
                    continue
                scale = local[e]
                if old and any(old in atoms[p] for p in opt):
                    opt = _replace(opt, old, new, atoms, trans)
                    scale *= 0.60
                if opt and all(p in valid for p in opt):
                    dist[e][opt] += scale
                    matched[e] = opt
            if old and opts[old]:
                opt = _replace(opts[old], old, new, atoms, trans)
                if opt and all(p in valid for p in opt):
                    dist[new][opt] += 0.42 * w
                    if w > 0.25:
                        matched[new] = opt
            extra = opts[""]
            if all(p in valid and not (atoms[p] & active) for p in extra):
                dist[""][extra] += w
            if len(matched) >= 2:
                keys = tuple(sorted(matched))
                v = w * (0.52 if new in matched else 1.0)
                joint[keys][tuple(matched[e] for e in keys)] += v

    if not dist[""]:
        dist[""][()] = 1.0
    choices = {}
    for e in roles:
        d = dist[e]
        if not d:
            d[()] = 1.0
        total = sum(d.values())
        d = {opt: v / total for opt, v in d.items()}
        dist[e] = d
        best = sorted(d.items(), key=lambda z: (-z[1], z[0]))
        choices[e] = [(opt, v) for opt, v in best[:8]
                      if v >= best[0][1] * 0.012]
    order = sorted(roles, key=lambda e: (not e, -choices[e][0][1], e))
    beam = {(): 1.0}
    for e in order:
        nxt = {}
        for r, value in beam.items():
            if e and any(e in atoms[p] for p in r):
                obs = tuple(p for p in r if e in atoms[p])
                prob = dist[e].get(obs, 0.025)
                nxt[r] = max(nxt.get(r, 0.0), value * prob)
            for opt, prob in choices[e]:
                route = tuple(sorted(set(r).union(opt)))
                v = value * prob
                if v > nxt.get(route, 0.0):
                    nxt[route] = v
        beam = dict(sorted(nxt.items(), key=lambda x: (-x[1], x[0]))[:54])

    patterns = []
    weight = 0.0
    for keys, table in joint.items():
        other = tuple(e for e in roles if e not in keys)
        patterns.append((keys, table, other))
        weight += sum(table.values())
    best = None
    high = -1.0
    for r in sorted(beam):
        if not r:
            continue
        obs = {e: tuple(p for p in r if e in atoms[p]) for e in a}
        obs[""] = tuple(p for p in r if not (atoms[p] & active))
        probs = {}
        base = 1.0
        balance = 1.0
        for e in roles:
            opt = obs[e]
            v = dist[e].get(opt)
            if v is None:
                v = 0.0001
                if opt:
                    for sub, z in choices[e]:
                        if sub and all(p in opt for p in sub):
                            v = max(v, 0.055 * z)
                    if e and all(len(atoms[p] & active) > 1 for p in opt):
                        v = max(v, 0.022)
            if e and not opt and () not in dist[e]:
                v *= 0.001
            if e and opt and all(len(atoms[p] & active) > 1 for p in opt):
                v = v ** 0.72
                for x in a:
                    if x != e and x in atoms[opt[0]] and x not in ("C", "N"):
                        need = f[e] * min(parsed[p].get(x, 0) / parsed[p][e]
                                          for p in opt)
                        if need > 1.08 * f[x]:
                            balance *= max(0.06, (f[x] / need) ** 2.4)
            probs[e] = v
            base *= v
        support = 0.0
        for keys, table, other in patterns:
            v = table.get(tuple(obs[e] for e in keys), 0.0)
            if v:
                for e in other:
                    v *= probs[e]
                support += v
        score = balance * (base + support / (3.0 + 0.72 * weight))
        if score > high:
            best, high = r, score
    return list(best) if best else []
