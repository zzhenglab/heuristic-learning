import math
import re
import itertools

_GROUPS = (
  (1, "Li Na K Rb Cs Fr"),
  (2, "Be Mg Ca Sr Ba Ra"),
  (3, "Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Ac"),
  (4, "Ti Zr Hf"), (5, "V Nb Ta"), (6, "Cr Mo W"),
  (3, "Mn Tc Re"), (3, "Fe Ru Os"), (2, "Co Rh Ir"),
  (2, "Ni Pd Pt"), (2, "Cu Ag Au"), (2, "Zn Cd Hg"),
  (3, "Al Ga In Tl"), (4, "Si Ge Sn Pb"),
  (3, "As Sb Bi"), (4, "Th U Np Pu"), (3, "B"),
  (4, "C"), (-3, "N"), (5, "P"), (-2, "S Se Te"),
  (-1, "F Cl Br I"), (-2, "O"), (1, "H"),
)
_CHEM = {e: (i, v) for i, (v, names) in enumerate(_GROUPS)
         for e in names.split()}

def _parse(f):
  stack = [{}]
  last = None
  for t in re.findall(r"[A-Z][a-z]?|\d+(?:\.\d*)?|\.\d+|[()]", f):
    if t == "(":
      stack.append({})
      last = None
    elif t == ")":
      if len(stack) > 1:
        last = stack.pop()
        d = stack[-1]
        for e, a in last.items():
          d[e] = d.get(e, 0.0) + a
      else:
        last = None
    elif t[0] in "0123456789.":
      if last:
        k = float(t) - 1.0
        d = stack[-1]
        for e, a in last.items():
          d[e] += k * a
      last = None
    else:
      last = {t: 1.0}
      d = stack[-1]
      d[t] = d.get(t, 0.0) + 1.0
  return {e: a for e, a in stack[0].items() if a > 0}

def _charge(a, e):
  if e not in a:
    return 99
  b = 0.0
  for x in sorted(a):
    if x != e:
      v = _CHEM.get(x, (30, 0))[1]
      if "O" in a:
        if x in ("S", "Se", "Te") and a["O"] >= 3 * a[x]:
          v = 6
        elif x == "N" and a["O"] >= 3 * a[x]:
          v = 5
        elif x in ("As", "Sb") and a["O"] >= 3 * a[x]:
          v = 5
      elif x in ("P", "As", "Sb"):
        v = -3
      b += v * a[x]
  return max(-19, min(19, round(-2.0 * b / a[e])))

def _context(a):
  k = tuple(sorted(x for x in a if x not in ("H", "O")))
  if not k:
    return frozenset(), {}
  g = {x: _CHEM.get(x, (30, 0))[0] for x in k}
  m = max(a[x] for x in k)
  total = sum(a[x] for x in k)
  b = {x: round(10 * a[x] / m) for x in k}
  u = {x: round(16 * a[x] / total) for x in k}
  v = {x: round(8 * a[x] / total) for x in k}
  h = {x: round(4 * a[x] / total) for x in k}
  ox = round(6 * a.get("O", 0) / total)
  has = "O" in a
  an = tuple(x for x in sorted(a) if x in
             ("O", "N", "C", "P", "S", "Se", "Te", "F", "Cl", "Br", "I"))
  shape = tuple(sorted(b[x] for x in k if b[x] > 0))
  fam = tuple(sorted(g.values()))
  proto = tuple(sorted((g[x], b[x]) for x in k if b[x] > 0))
  c = {}
  for e in k:
    val = _charge(a, e)
    z = tuple(x for x in k if x != e)
    tokens = [(1, has), (2, an), (3, shape, b[e], ox),
              (4, len(k), has), (5, val, has),
              (6, b[e], has), (7, fam, has),
              (8, proto, ox, b[e]), (9, ox, an)]
    masks = []
    host = tuple((x, h[x]) for x in z if h[x] > 0)
    if host:
      masks.append((31, host, h[e], round(3 * a.get("O", 0) / total)))
    pairs = tuple((x, u[x]) for x in z)
    coarse = tuple((x, v[x]) for x in z)
    full = tuple((x, h[x]) for x in z)
    parent = (34, full, h[e], ox, has)
    for i, x in enumerate(z):
      ratio = round(12 * a[e] / (a[e] + a[x]))
      tokens.extend([(10, x), (11, g[x]),
                     (12, x, ratio, has), (13, x, an),
                     (15, g[x], b[x], b[e], has),
                     (16, z[:i] + z[i+1:], g[x], has)])
      for j, y in enumerate(z[:i]):
        tokens.append((14, y, x))
        if len(z) > 2:
          remain = pairs[:j] + pairs[j+1:i] + pairs[i+1:]
          types = tuple(sorted(((g[x], u[x]), (g[y], u[y]))))
          masks.append((33, remain, types, u[e], ox))
      if len(z) > 1:
        role = g[x] if 16 <= g[x] <= 21 else 0
        masks.append((30, pairs[:i] + pairs[i+1:], u[e], u[x], ox, role))
        masks.append((32, coarse[:i] + coarse[i+1:], v[e], v[x], ox, g[x]))
        if len(z) == 2 and a[x] <= .18 * total:
          masks.append((34, full[:i] + full[i+1:], h[e], ox, has))
      else:
        masks.append((35, g[x], u[e], u[x], ox, has))
    c[e] = (tuple(dict.fromkeys(tokens)), val, a, tuple(masks), parent)
  return frozenset(k), c

def _modify(table, rows, sign):
  for s, c, ids, events, wt in rows:
    for e, q, keys in events:
      t = table[e]
      for key in keys:
        d = t.get(key)
        if d is None:
          d = {-1: 0}
          t[key] = d
        d[-1] += sign
        d[q] = d.get(q, 0) + sign

def _choices(table, info, s, e):
  if e not in table:
    return []
  base = table[e][()]
  choices = [(-n, q) for q, n in base.items()
             if q >= 0 and n > 0 and info[q][2] <= s]
  choices.sort()
  return [q for n, q in choices[:9]]

def _single(t, info, q, c):
  tokens, val, a, masks, parent = c
  base = t[()]
  p = base[q] / base[-1]
  v = [0.0] * 22
  v[0] = math.log(p)
  for key in tokens:
    d = t.get(key)
    if d and d[-1]:
      n = d[-1]
      h = d.get(q, 0)
      v[key[0]] += math.log((h / p + 5.0) / (n + 5.0))
  e, items, req, tag, cv, ratios = info[q]
  if abs(val) <= 16 and abs(cv) <= 16:
    v[17] = 1.0 if val == cv else -min(abs(val - cv) / 6.0, 1.0)
  v[18] = float(tag == (False, ()))
  v[19] = float(bool(req))
  for x, ratio in ratios:
    frac = a[e] * ratio / a[x]
    if abs(frac - 1.0) < .015:
      v[20] = 1.0
    if frac > 1.04:
      v[21] = 1.0
  return v

def _pair(table, info, q, r):
  e, a, ne, h, ve, ae = info[q]
  f, b, nf, j, vf, af = info[r]
  u = v = w = 0.0
  for x, i, y, k, tag in ((e, q, f, r, j), (f, r, e, q, h)):
    t = table[x]
    base = t[()]
    n = base.get(i, 0)
    if not n:
      continue
    p = n / base[-1]
    d = t.get((10, y))
    pp = p
    if d and d[-1]:
      pp = (d.get(i, 0) + 5.0 * p) / (d[-1] + 5.0)
    d = t.get((20, k))
    if d and d[-1]:
      u += math.log((d.get(i, 0) / pp + 3.0) / (d[-1] + 3.0))
    d = t.get((21, y, tag))
    if d and d[-1]:
      v += math.log((d.get(i, 0) / pp + 4.0) / (d[-1] + 4.0))
    d = t.get((22, tag))
    if d and d[-1]:
      w += math.log((d.get(i, 0) / p + 12.0) / (d[-1] + 12.0))
  shared = any(x in b for x in a)
  conflict = (e in nf or f in ne) and not shared
  return (0.5 * u, 0.5 * v, 0.5 * w,
          float(h == j), float(h == j == (False, ())),
          float(shared), float(conflict))

def _dot(a, b):
  return sum(x * y for x, y in zip(a, b))

def _routes(table, info, w, s, c, gold, minimum=1):
  training = gold is not None
  slots = []
  features = {}
  for e in sorted(s):
    opts = _choices(table, info, s, e)
    if not training and len(s) == 1 and e in table:
      valid = sorted(q for q, n in table[e][()].items()
                     if q >= 0 and n and info[q][2] <= s
                     and len(info[q][1]) >= minimum)
      if valid:
        opts = valid
    if not opts or (training and gold.get(e) not in opts):
      continue
    if len(opts) == 1:
      scores = [(0.0, opts[0])]
      features[opts[0]] = ()
    else:
      scores = []
      for q in opts:
        x = _single(table[e], info, q, c[e])
        features[q] = x
        scores.append((-_dot(w, x), q))
      scores.sort()
      if training:
        keep = scores[:5]
        for row in scores[5:]:
          if row[1] == gold[e]:
            keep.append(row)
        scores = keep
      else:
        scores = scores[:6]
    slots.append((len(scores), e, scores))
  slots.sort()
  scale = 1.0 / math.sqrt(max(1, len(slots) - 1))
  pw = w[22:29]
  beam = [(0.0, ())]
  truth = ()
  prev = []
  width = 24 if training else 36
  for n, e, scores in slots:
    edge = {}
    for value, q in scores:
      jump = {}
      for r in prev:
        y = _pair(table, info, r, q)
        jump[r] = -scale * _dot(pw, y)
        if training:
          features[(r, q)] = y
      edge[q] = jump
    expanded = []
    for cost, ids in beam:
      for value, q in scores:
        z = cost + value
        jump = edge[q]
        for r in ids:
          z += jump[r]
        expanded.append((z, ids + (q,)))
    expanded.sort()
    beam = expanded[:width]
    if training:
      truth += (gold[e],)
      if len(expanded) > width and all(ids != truth for z, ids in beam):
        for row in expanded[width:]:
          if row[1] == truth:
            beam.append(row)
            break
    prev.extend(q for value, q in scores)
  return beam, truth, features, scale

def _mass(beam):
  peak = min(z for z, ids in beam)
  mass = {}
  norm = 0.0
  for z, ids in beam:
    p = math.exp(peak - z)
    norm += p
    for q in ids:
      mass[q] = mass.get(q, 0.0) + p
  return {q: 3.0 * max(.025, p / norm) for q, p in mass.items()}

def _adjust(beam, truth, table, info, c, w):
  grad = [0.0] * 5
  if len(c) < 2 or len(beam) < 2:
    return beam, grad
  mass = _mass(beam)
  votes = {}
  active = set()
  for q in mass:
    e = info[q][0]
    t = table[e]
    values = [0.0] * 5
    parent = c[e][4]
    for key in c[e][3] + (parent,):
      if key[0] == 31 and len(key[1]) + 1 == len(c):
        continue
      if key[0] == 34 and key != parent:
        continue
      count = t.get(key)
      if count and count.get(q, 0):
        j = max(0, key[0] - 31)
        values[j] += 4.0 * count[q] / (3.0 + count[-1])
        active.add(j)
    votes[q] = values
  current = beam
  for group in ((0,), (1, 2), (3, 4)):
    indexes = tuple(j for j in group if j in active)
    if not indexes:
      continue
    if current is not beam:
      mass = _mass(current)
    bonus = {}
    for q, p in mass.items():
      bonus[q] = tuple(math.log(1.0 + votes[q][j] / p) for j in indexes)
    new = []
    vals = []
    for cost, ids in current:
      x = tuple(sum(bonus[q][i] for q in ids) for i in range(len(indexes)))
      z = cost - sum(w[29 + j] * a for j, a in zip(indexes, x))
      new.append((z, ids))
      if truth is not None:
        vals.append(x)
        if ids == truth:
          target = x
    if truth is not None:
      peak = min(z for z, ids in new)
      probs = [math.exp(peak - z) for z, ids in new]
      norm = sum(probs)
      for i, j in enumerate(indexes):
        grad[j] = target[i] - sum(p * x[i] for p, x in zip(probs, vals)) / norm
    current = new
  return sorted(current), grad

def _gradient(beam, truth, features, scale, size):
  peak = beam[0][0]
  probs = [math.exp(peak - z) for z, ids in beam]
  norm = sum(probs)
  diff = {}
  for p, row in zip(probs, beam):
    ids = row[1]
    a = float(ids == truth) - p / norm
    for q in ids:
      diff[q] = diff.get(q, 0.0) + a
    a *= scale
    for edge in itertools.combinations(ids, 2):
      diff[edge] = diff.get(edge, 0.0) + a
  grad = [0.0] * size
  for key, value in diff.items():
    start = 0 if isinstance(key, int) else 22
    for j, x in enumerate(features[key]):
      grad[start + j] += value * x
  return grad

def fit(train):
  parsed = {}
  seen = {}
  count = {}
  rows = []
  for f, routes in sorted(train):
    a = _parse(f)
    s, c = _context(a)
    for route in sorted(routes):
      r = tuple(sorted(set(route) - {"O2", "H2O"}))
      for p in r:
        if p not in parsed:
          parsed[p] = _parse(p)
          seen[p] = {}
          count[p] = 0
        count[p] += 1
        d = seen[p]
        for e in parsed[p]:
          if e in s:
            d[e] = d.get(e, 0) + 1
      rows.append((tuple(sorted(a)), s, c, r, 1.0 / len(routes)))
  minimum = min(len(row[3]) for row in rows) if rows else 1
  core = {}
  for p in parsed:
    core[p] = frozenset(e for e, n in seen[p].items()
                        if 2 * n >= count[p])
  index = {}
  info = []
  table = {}
  groups = {}
  for system, s, c, route, wt in rows:
    ids = []
    for e in sorted(s):
      items = tuple(p for p in route if e in core[p])
      if not items:
        items = tuple(p for p in route if e in parsed[p])
      if not items:
        continue
      key = (e, items)
      if key not in index:
        index[key] = len(info)
        req = set()
        extra = set()
        for p in items:
          req.update(core[p])
          extra.update(set(parsed[p]) - core[p] - {e})
        req.discard(e)
        tag = (len(items) > 1 or bool(req), tuple(sorted(extra)))
        cv = 99
        ratios = ()
        if len(items) == 1:
          pa = parsed[items[0]]
          cv = _charge(pa, e)
          ratios = tuple((x, pa[x] / pa[e]) for x in sorted(req))
        info.append((e, items, frozenset(req), tag, cv, ratios))
        table.setdefault(e, {})
      ids.append(index[key])
    if not ids:
      continue
    events = []
    for q in ids:
      e = info[q][0]
      keys = [()]
      keys.extend(c[e][0])
      keys.extend(c[e][3])
      for r in ids:
        if r != q:
          f = info[r][0]
          tag = info[r][3]
          keys.extend(((20, r), (21, f, tag), (22, tag)))
      events.append((e, q, tuple(keys)))
    groups.setdefault(system, []).append((s, c, tuple(ids), events, wt))
  systems = sorted(groups)
  for system in systems:
    _modify(table, groups[system], 1)
  w = [1.0, .4, .33, .08, .05, .20, .05, .10, .12, .06,
       .14, .04, .10, .09, .12, .05, .13, .18, 0.0, 0.0,
       .45, -1.0, .35, .15, .15, .15, .25, 1.0, -1.8,
       .25, .10, .10, .10, .10]
  size = len(w)
  accum = [9.0] * size
  avg = [0.0] * size
  steps = 0
  for stripe in range(31):
    for system in systems[stripe::31]:
      block = groups[system]
      _modify(table, block, -1)
      for s, c, ids, events, wt in block:
        gold = {info[q][0]: q for q in ids}
        beam, truth, features, scale = _routes(table, info, w, s, c, gold)
        if len(beam) < 2:
          continue
        grad = _gradient(beam, truth, features, scale, size)
        unused, extra = _adjust(beam, truth, table, info, c, w)
        grad[29:] = extra
        steps += 1
        for j in range(size):
          g = grad[j] * wt
          accum[j] += g * g
          w[j] += .17 * g / math.sqrt(accum[j])
          if j >= 29:
            w[j] = min(1.0, max(0.0, w[j]))
          avg[j] += w[j]
      _modify(table, block, 1)
  if steps:
    w = [x / steps for x in avg]
  return (table, info, tuple(w), minimum), size + 1, 0

def predict(state, formula):
  table, info, w, minimum = state
  s, c = _context(_parse(formula))
  beam, truth, features, scale = _routes(table, info, w, s, c, None, minimum)
  beam, unused = _adjust(beam, None, table, info, c, w)
  totals = {}
  peak = beam[0][0]
  for cost, ids in beam:
    route = tuple(sorted({p for q in ids for p in info[q][1]
                          if p and p not in ("H2O", "O2")}))
    if route:
      totals[route] = totals.get(route, 0.0) + math.exp(peak - cost)
  if not totals:
    return []
  return list(min((len(r) < minimum, -v, r) for r, v in totals.items())[2])
