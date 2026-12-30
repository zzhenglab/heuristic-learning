import re
from math import log, exp, sqrt
from collections import Counter, defaultdict
from itertools import combinations

def _parse(f):
  st = [Counter()]
  for t,n in re.findall(r'([A-Z][a-z]?|[()\[\]])(\d*\.?\d*)',f):
    q = float(n) if n and n != '.' else 1.0
    if t in ('(', '['):
      st.append(Counter())
    elif t in (')', ']'):
      if len(st)>1:
        b = st.pop()
        for x in b:
          st[-1][x] += b[x]*q
    else:
      st[-1][t] += q
  while len(st)>1:
    b = st.pop()
    st[-1].update(b)
  return st[0]

def _group(x):
  groups = (
    'Li Na K Rb Cs Fr','Be Mg Ca Sr Ba Ra',
    'Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu',
    'Ti Zr Hf','V Nb Ta','Cr Mo W','Mn Tc Re',
    'Fe Ru Os','Co Rh Ir','Ni Pd Pt','Cu Ag Au',
    'Zn Cd Hg','Al Ga In Tl','Si Ge Sn Pb',
    'P As Sb Bi','S Se Te','F Cl Br I','Th U Np Pu')
  for i,g in enumerate(groups):
    if x in g.split():
      return str(i)
  return x

def _charge(x,g):
  special = {'Ag':1,'Pb':2,'Bi':3,'B':3,'Ce':4,
             'C':4,'N':5,'Te':4,'Ru':4,'Sb':5}
  if x in special:
    return special[x]
  z = (1,2,3,4,5,6,3,3,2,2,2,2,3,4,5,6,-1,4)
  return z[int(g)] if g.isdigit() else 3

def _desc(f):
  d = _parse(f)
  a = tuple(sorted(x for x in d if x not in ('O','H')))
  z = sum(d[x] for x in a) or 1.0
  v = {x:d[x]/z for x in a}
  o = d.get('O',0.0)/z
  an = tuple(x for x in (
    'O','H','F','Cl','Br','I','N','C','S',
    'Se','Te','P','As','B','Si') if x in d)
  grp = {x:_group(x) for x in a}
  g = tuple(sorted(grp.values()))
  pat = (round(o,2),tuple(sorted(round(v[x],3) for x in a)))
  gv = Counter()
  for x in a:
    gv[grp[x]] += v[x]
  res = 2*o-sum(_charge(x,grp[x])*v[x] for x in a) if o else 0.0
  sites = {}
  for x in a:
    sites[x] = tuple(u for u in a if u!=x
                     and abs(d[x]-round(d[x]))>0.0001
                     and abs(d[x]+d[u]-round(d[x]+d[u]))<0.001)
  prof = tuple(x for h,q,x in sorted((grp[x],v[x],x) for x in a))
  return a,v,o,an,g,pat,dict(gv),res,grp,d,sites,prof

def _keys(d,x):
  a,v,o,an,g,pat,gv,res,grp,raw = d[:10]
  q = v[x]
  b = min(14,int(-2.4*log(max(q,0.00001))))
  ox = o>0
  r = max(-9,min(9,round(2*res/max(q,0.035))))
  host = tuple(sorted(grp[u] for u in a if u!=x and v[u]>=0.09))
  return (None,('o',ox),('a',an),('b',ox,b),
          ('v',an,b),('g',ox,g),('m',pat,round(q,3)),
          ('q',ox,r),('r',an,r),
          ('f',round(raw.get('O',0),1),round(4*raw[x])),
          ('t',round(12*o),round(12*q)),
          ('h',round(12*o),host))

def _bond(d,x,u):
  v = d[1]
  r = round(2*log((v[x]+0.0001)/(v[u]+0.0001)))
  return ('p',u,bool(d[2]),max(-8,min(8,r)))

def _add(state,rows):
  tab,joint,sty,forms,atoms,req,idx,ex = state
  seen = set()
  for d,routes in rows:
    a = d[0]
    aset = set(a)
    ox = bool(d[2])
    others = {x:a[:i]+a[i+1:] for i,x in enumerate(a)}
    keys = {x:_keys(d,x)+others[x]+tuple(
      _bond(d,x,u) for u in others[x])+tuple(
      ('s',u,ox) for u in d[10][x]) for x in a}
    labels = []
    for route in routes:
      for p in route:
        if p not in atoms:
          atoms[p] = frozenset(_parse(p))
      lab = {}
      for x in a:
        y = tuple(p for p in route if x in atoms[p])
        lab[x] = y
        k = (x,y)
        if k not in sty:
          sty[k] = tuple(sorted(
            tuple(sorted(atoms[p]-{x})) for p in y))
          forms[k] = tuple(sorted(
            re.sub(x+'(?![a-z])','@',p) for p in y))
          need = set()
          for p in y:
            need.update(atoms[p])
          req[k] = need & aset
        else:
          req[k].intersection_update(aset)
        for key in keys[x]:
          tab[x,key][y] += 1
        token = (a,d[3],x,y)
        if token not in seen:
          seen.add(token)
          tab[x,'*'][y] += 1
          tab[x,('A',d[3])][y] += 1
          for u in others[x]:
            tab[x,('D',ox,u)][y] += 1
          for u,z in combinations(others[x],2):
            tab[x,('T',ox,u,z)][y] += 1
        for g,m in ((None,sty[k]),(d[8][x],forms[k])):
          tab[ox,g,None][m] += 1
          tab[ox,g,others[x]][m] += 1
      for x,u in combinations(a,2):
        y,z = lab[x],lab[u]
        sy,sz = sty[x,y],sty[u,z]
        joint[x,u,y,z] += 1
        joint[x,y,sz] += 1
        joint[u,z,sy] += 1
        joint[x,sz] += 1
        joint[u,sy] += 1
      labels.append(lab)
    i = len(ex)
    ex.append((d,tuple(labels)))
    idx[d[4],ox].append(i)
    for pair in combinations(a,2):
      idx[pair].append(i)
  for c in tab.values():
    c[None] = sum(c.values())-c.get(None,0)

def _neighbors(d,idx,ex,forms):
  a,v,o,an,g,pat,gv,res = d[:8]
  overlap = Counter()
  for pair in combinations(a,2):
    overlap.update(idx.get(pair,()))
  rough = []
  vs = tuple(v.items())
  na = len(a)
  for i,n in overlap.items():
    other = ex[i][0]
    w,h = other[1],other[2]
    m = 0.0
    for x,f in vs:
      q = w.get(x,0.0)
      m += q if q<f else f
    dist = (3.1*(1-m)+3.0*(1-2.0*n/(na+len(other[0])))
            +2.0*abs(o-h)/(0.4+o+h)
            +2.2*((o>0)!=(h>0))
            +0.85*(an!=other[3])+0.3*(g!=other[4])
            +0.65*(pat!=other[5]))
    rough.append((dist,i))
  rough.sort()
  ranked = []
  gs = tuple(gv.items())
  for dist,i in rough[:72]:
    gw = ex[i][0][6]
    gm = 0.0
    for x,f in gs:
      q = gw.get(x,0.0)
      gm += q if q<f else f
    ranked.append((dist+0.9*(1-gm),i))
  ranked.sort()
  near = {x:tuple(Counter() for i in range(5)) for x in a}
  votes = defaultdict(Counter)
  seen = Counter()
  for dist,i in ranked[:36]:
    other,labels = ex[i]
    if not labels:
      continue
    w = other[1]
    sys = (other[0],other[3])
    seen[sys] += 1
    shared = tuple(j for j,x in enumerate(a) if x in w)
    broad = exp(2.0-dist)/len(labels)
    sharp = exp(4.0-2.8*dist)/len(labels)
    for lab in labels:
      vals = tuple(lab[a[j]] for j in shared)
      votes[shared][vals] += sharp
      for j in shared:
        x = a[j]
        y = lab[x]
        r = abs(v[x]-w[x])/(v[x]+w[x]+0.0001)
        c,e,f = near[x][:3]
        dr = abs(res/max(v[x],0.04)-other[7]/max(w[x],0.04))
        c[y] += broad/(1+2*r)
        e[y] += sharp/(1+5*r)
        f[y] += broad*exp(0.8-1.8*r-min(2,0.6*dr))/seen[sys]
  prof = d[11]
  for i in idx.get((g,bool(o)),()):
    other,labels = ex[i]
    w,h = other[1],other[2]
    n = sum(x in w for x in a)
    if not n or not labels:
      continue
    cost = (8*abs(o-h)/(0.5+o+h)+1.5*(an!=other[3])
            +2*(1-n/na)+8*sum(abs(v[x]-w[u])
                              for x,u in zip(prof,other[11])))
    if cost>6.5:
      continue
    mp = dict(zip((x for x in prof if x not in w),
                  (u for u in other[11] if u not in v)))
    for x in a:
      u = mp.get(x,x)
      r = abs(v[x]-w[u])/(v[x]+w[u]+0.0001)
      wt = exp(2.5-cost-2*r)/len(labels)
      for lab in labels:
        if x==u:
          near[x][3][lab[u]] += wt
        else:
          near[x][4][forms[u,lab[u]]] += wt
  for group in near.values():
    for c in group:
      c[None] = sum(c.values())
  return near,votes

def _ratio(c,y,p,alpha):
  if not c:
    return 0.0
  return log((c.get(y,0.0)+alpha*p)/((c.get(None,0.0)+alpha)*p))

def _enrich(b,c,m):
  if not b or not c:
    return 0.0
  p = (b.get(m,0)+0.5)/(b[None]+1)
  return log((c.get(m,0)+0.5+4*p)/(0.5+(c[None]+4)*p))

def _dot(w,f):
  return sum(a*b for a,b in zip(w,f))

def _prior():
  return [1,.15,.13,.07,.08,.08,.07,.08,.06,.05,.06,.05,
          .13,.04,.10,.08,.14,.13,.09,.05,.06,-.08,
          .20,.06,.07,.09,.15,.07,.08,.33,.16,.17,.10]

def _pair(x,y,py,u,z,pz,tab,joint,sty):
  c = tab.get((x,u))
  n = c.get(None,0) if c else 0
  a = c.get(y,0) if c else 0
  e = tab.get((u,x))
  b = e.get(z,0) if e else 0
  k = joint.get((x,u,y,z),0)
  pq = py*pz
  raw = log((k+0.25+5*pq)/(0.25+(n+5)*pq))
  assoc = log((k+0.45+2*pq)/(0.45+2*pq+a*b/max(1,n)))
  sy,sz = sty[x,y],sty[u,z]
  v = log((joint.get((x,y,sz),0)+0.4+5*py) /
          (0.4+(joint.get((x,sz),0)+5)*py))
  w = log((joint.get((u,z,sy),0)+0.4+5*pz) /
          (0.4+(joint.get((u,sy),0)+5)*pz))
  return raw,assoc,v+w

def _choices(state,d):
  tab,joint,sty,forms,atoms,req,idx,ex = state
  a = d[0]
  if not a or any((x,None) not in tab for x in a):
    return []
  aset = set(a)
  near,votes = _neighbors(d,idx,ex,forms)
  prior = _prior()
  ox = bool(d[2])
  opts = []
  cross = False
  for i,x in enumerate(a):
    others = a[:i]+a[i+1:]
    cs = [tab.get((x,k)) for k in _keys(d,x)]
    base = cs[0]
    denom = base[None]+0.15*(len(base)-1)
    pcs = [tab[x,u] for u in others if (x,u) in tab]
    bonds = [tab.get((x,_bond(d,x,u))) for u in others]
    site = [tab.get((x,('s',u,ox))) for u in d[10][x]]
    sb = tab[x,'*']
    sa = tab.get((x,('A',d[3])))
    spairs = [tab[x,('D',ox,u)] for u in others
              if (x,('D',ox,u)) in tab]
    triples = [tab[x,('T',ox,u,z)] for u,z in combinations(others,2)
               if (x,('T',ox,u,z)) in tab]
    g = d[8][x]
    bg = tab.get((ox,g,None))
    cg = tab.get((ox,g,others))
    local = []
    for y,cnt in base.items():
      if y is None or not req[x,y]<=aset:
        continue
      p = (cnt+0.15)/denom
      vec = [log(p)]
      for c,s in zip(cs[1:],(9,5,9,5,6,4,7,5,6,5,5)):
        vec.append(_ratio(c,y,p,s))
      pair = [_ratio(c,y,p,5) for c in pcs]
      vec.append(sum(pair)/max(1,len(pair)))
      vec.append(max(pair) if pair else 0.0)
      for group in (bonds,site):
        vec.append(sum(_ratio(c,y,p,5) for c in group) /
                   max(1,len(group)))
      for c,s in zip(near[x],(3.5,1.7,3.0)):
        vec.append(_ratio(c,y,p,s))
      vec.append(_enrich(tab.get((ox,None,None)),
                         tab.get((ox,None,others)),sty[x,y]))
      vec.append(_enrich(bg,cg,forms[x,y]))
      vec.append(float(len(y)))
      sp = (sb[y]+0.15)/(sb[None]+0.15*(len(sb)-1))
      vec.extend((log(sp/p),_ratio(sa,y,sp,5)))
      for group in (spairs,triples):
        vec.append(sum(_ratio(c,y,sp,4) for c in group) /
                   max(1,len(group)))
      vec.append(_ratio(near[x][3],y,p,3.0))
      vec.append(_enrich(bg,near[x][4],forms[x,y]))
      local.append((_dot(prior,vec),y,p,tuple(vec)))
    if not local:
      return []
    local.sort(reverse=True)
    local = local[:4]
    if not cross:
      cross = any(len(atoms[p]&aset)>1 for op in local for p in op[1])
    opts.append(local)
  beam = [(0.0,())]
  for local in opts:
    nxt = [(s+op[0],path+(j,))
           for s,path in beam for j,op in enumerate(local)]
    nxt.sort(reverse=True)
    beam = nxt[:16]
  out = []
  cache = {}
  pairs = tuple(combinations(range(len(a)),2))
  scale = max(1,len(a)-1)
  for _,path in beam:
    chosen = [opts[j][k] for j,k in enumerate(path)]
    ys = tuple(op[1] for op in chosen)
    if cross:
      route = tuple(sorted(set(p for y in ys for p in y)))
      if any(tuple(p for p in route if x in atoms[p])!=y
             for x,y in zip(a,ys)):
        continue
    else:
      route = tuple(sorted(p for y in ys for p in y))
    if not route:
      continue
    vec = [sum(col) for col in zip(*(op[3] for op in chosen))]
    r = s = t = eq = 0.0
    for j,k in pairs:
      key = (j,path[j],k,path[k])
      if key not in cache:
        cache[key] = _pair(
          a[j],ys[j],chosen[j][2],a[k],ys[k],chosen[k][2],
          tab,joint,sty)
      q,h,l = cache[key]
      r += q
      s += h
      t += l
      if ys[j] and a[k] in d[10][a[j]]:
        eq += forms[a[j],ys[j]]==forms[a[k],ys[k]]
    support = sum(c.get(tuple(ys[j] for j in shared),0.0)
                  for shared,c in votes.items())
    vec.extend((r/scale,s/scale,t/scale,log(1+support),eq))
    out.append((route,tuple(vec)))
  if not out:
    route = tuple(sorted(set(p for op in opts for p in op[0][1])))
    if route:
      return [(route,(0.0,)*len(prior))]
  return out

def _fold(d):
  alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
  return sum((i+1)*(alphabet.index(c)+1)
             for i,c in enumerate(''.join(d[0]+d[3])))%3

def _learn(data):
  start = _prior()
  w = start[:]
  accum = [1.0]*len(w)
  avg = [0.0]*len(w)
  order = list(range(len(data)))
  seed = 173
  for epoch in range(5):
    for i in range(len(order)-1,0,-1):
      seed = (1664525*seed+1013904223)%4294967296
      j = seed%(i+1)
      order[i],order[j] = order[j],order[i]
    for i in order:
      features,truth = data[i]
      scores = [_dot(w,f) for f in features]
      best = max(scores)
      prob = [exp(s-best) for s in scores]
      total = sum(prob)
      accepted = sum(p for p,y in zip(prob,truth) if y)
      if accepted<=0:
        continue
      weight = (accepted/total)**0.32 if epoch>=2 else 1.0
      diff = [weight*((p/accepted if y else 0.0)-p/total)
              for y,p in zip(truth,prob)]
      for k,col in enumerate(zip(*features)):
        grad = sum(q*v for q,v in zip(diff,col))
        grad += 0.003*(start[k]-w[k])
        accum[k] += grad*grad
        w[k] += 0.085*grad/sqrt(accum[k])
    if epoch>=2:
      avg = [a+b for a,b in zip(avg,w)]
  return tuple(a/3 for a in avg)

def fit(train):
  rows,held = [],[]
  for f,routes in sorted(train):
    clean = tuple(sorted(set(
      tuple(sorted(set(r)-{'O2','H2O'})) for r in routes)))
    if clean:
      d = _desc(f)
      if _fold(d)==0:
        held.append((d,clean))
      else:
        rows.append((d,clean))
  state = (defaultdict(Counter),Counter(),{},{},{},{},
           defaultdict(list),[])
  _add(state,rows)
  learn = []
  for d,gold in held:
    choices = _choices(state,d)
    if len(choices)<2:
      continue
    good = [route in gold for route,f in choices]
    n = sum(good)
    if not n or n==len(good):
      continue
    ref = choices[0][1]
    features = [tuple(v-b for v,b in zip(f,ref))
                for route,f in choices]
    learn.append((features,good))
  weights = _learn(learn)
  learn = None
  _add(state,held)
  full = (dict(state[0]),)+state[1:6]+(dict(state[6]),state[7])
  return (full,weights),len(weights),len(state[7])

def predict(state,formula):
  full,weights = state
  choices = _choices(full,_desc(formula))
  if not choices:
    return []
  return list(max((_dot(weights,f),route)
                  for route,f in choices)[1])
