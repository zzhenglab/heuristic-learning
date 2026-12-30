import re
import math
from collections import Counter

def _parse(s):
  t=re.findall(r'[A-Z][a-z]?|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|[()\[\]{}]',s)
  stack=[{}]
  i=0
  while i<len(t):
    x=t[i]
    i+=1
    if x in '([{':
      stack.append({})
      continue
    if x in ')]}':
      if len(stack)<2:
        continue
      part=stack.pop()
    elif 'A'<=x[0]<='Z':
      part={x:1.0}
    else:
      continue
    m=1.0
    if i<len(t) and t[i][0] in '0123456789.':
      m=float(t[i])
      i+=1
    d=stack[-1]
    for e in part:
      d[e]=d.get(e,0.0)+m*part[e]
  while len(stack)>1:
    part=stack.pop()
    for e in part:
      stack[-1][e]=stack[-1].get(e,0.0)+part[e]
  return {e:v for e,v in stack[0].items() if v>0}

def _groups():
  rows=(
    ('Li Na K Rb Cs Fr',1),('Be Mg Ca Sr Ba Ra',2),
    ('Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu',3),
    ('Ti Zr Hf',4),('V Nb Ta',5),('Mo W',6),
    ('Cr',3),('Mn Tc Re',3),('Fe Ru Os',3),
    ('Co Rh Ir',2),('Ni Pd Pt',2),('Cu Ag Au',2),
    ('Zn Cd Hg',2),('Al Ga In Tl',3),('B',3),
    ('Si Ge Sn',4),('Pb',2),('P As Sb',5),('Bi',3),
    ('S Se Te',6),('F Cl Br I',-1),('N',-3),
    ('C',4),('H',1),('O',-2),('Th U',4))
  g={}
  z={}
  for row,val in rows:
    a=row.split()
    for e in a:
      g[e]=a[0]
      z[e]=val
  r={}
  for i,row in enumerate(('H','C N','F Cl Br I','S Se Te','P As Sb B Si')):
    for e in row.split():
      r[e]=i
  return g,z,r

def _features(s,g,z):
  f=_parse(s)
  a=tuple(sorted(e for e in f if e!='O'))
  total=sum(f[e] for e in a) or 1.0
  d={e:f[e]/total for e in a}
  fg={}
  for e in a:
    k=g.get(e,e)
    fg[k]=fg.get(k,0.0)+d[e]
  ox=f.get('O',0.0)
  o=ox/(ox+total)
  an=frozenset(e for e in a if e in (
    'H','C','N','P','S','Se','Te','F','Cl','Br','I','B','Si'))
  if ox:
    m='O'
  elif 'S' in fg:
    m='S'
  elif 'F' in fg:
    m='F'
  elif 'N' in d:
    m='N'
  elif 'P' in fg:
    m='P'
  elif 'C' in d or 'B' in d:
    m='C'
  else:
    m='M'
  charge=-2*ox
  val={}
  for e in a:
    v=z.get(e,3)
    if not ox and e in ('S','Se','Te'):
      v=-2
    if not ox and e in ('P','As','Sb'):
      v=-3
    val[e]=v
    charge+=f[e]*v
  ctx={}
  pat=tuple(sorted(g.get(e,e) for e in a))
  for e in a:
    v=max(-5,min(8,round(val[e]-charge/f[e])))
    r=d[e]
    role=0 if r<.045 else 1 if r<.16 else 2 if r<.39 else 3
    ctx[e]=(v,role)
  sh=tuple(sorted(round(d[e],3) for e in a))
  return a,frozenset(a),d,frozenset(fg),fg,o,an,m,pat,ctx,sh

def _style(l,e,pe):
  return tuple(sorted(tuple(sorted(x for x in pe[p] if x!=e))
                      if p else ('*',) for p in l))

def _add(tab,k,item):
  if k not in tab:
    tab[k]=Counter()
  tab[k][item]+=1

def _keys(e,ft):
  a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
  v,r=ctx[e]
  return ((0,e),(1,e,m),(2,e,m,an),(3,e,m,pat),
          (4,e,m,v),(5,e,m,r),(8,e,m,round(40*o),round(24*d[e])),
          (9,e,m,v,r))

def _labels(a,A,route,pe,rk):
  ls={e:[] for e in a}
  extra=[]
  for p in route:
    active=pe[p]&A
    if not active:
      extra.append(p)
      continue
    top=max(rk.get(x,5) for x in active)
    for e in active:
      if rk.get(e,5)==top:
        ls[e].append(p)
      elif '' not in ls[e]:
        ls[e].append('')
  return {e:tuple(sorted(ls[e])) for e in a},tuple(extra)

def _postings(ft,g):
  a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
  keys=[]
  for e in a:
    for h in sorted(set(g.get(x,x) for x in a if x!=e)):
      keys.append((m,e,h))
    if len(a)<=3:
      keys.append((m,e,sh,round(o,2)))
  return keys

def fit(train):
  g,z,rk=_groups()
  C={}
  P={}
  T={}
  pe={'':frozenset()}
  raw={}
  pc={}
  ex=[]
  idx={}
  hist=Counter()
  for s,routes in sorted(train):
    ft=_features(s,g,z)
    a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
    if not a:
      continue
    keys={e:_keys(e,ft) for e in a}
    rows=[]
    rr=sorted(set(tuple(sorted(set(p for p in r if p and p not in ('O2','H2O'))))
                  for r in routes))
    for route in rr:
      if not route:
        continue
      for p in route:
        if p not in pe:
          raw[p]=_parse(p)
          pe[p]=frozenset(raw[p])
          pc[p]=Counter()
        c=pc[p]
        c['']+=1
        for x in sorted(pe[p]):
          if x in A or (x=='O' and o>0):
            c[x]+=1
      labs,extra=_labels(a,A,route,pe,rk)
      sig={e:_style(labs[e],e,pe) for e in a}
      for e in a:
        l=labs[e]
        for k in keys[e]:
          _add(C,k,l)
        other=set()
        fam=set()
        for x in a:
          if x!=e:
            _add(C,(6,e,m,x),l)
            fam.add(g.get(x,x))
            other.add(sig[x])
          if x>e:
            _add(P,(m,e,x),(l,labs[x]))
        for st in sorted(other):
          _add(T,(m,e,st),l)
        for h in sorted(fam):
          _add(C,(7,e,m,h),l)
      rows.append((labs,extra))
    if rows:
      j=len(ex)
      ex.append((A,d,G,fg,o,an,sh,ctx,tuple(rows)))
      hist[m,sh,round(o,3)]+=1
      for k in _postings(ft,g):
        idx.setdefault(k,[]).append(j)
      for e in a:
        idx.setdefault((m,e),[]).append(j)
        if len(a)==1:
          idx.setdefault((m,e,''),[]).append(j)
  N={k:sum(v.values()) for k,v in C.items()}
  U={k:sum(v.values()) for k,v in T.items()}
  return (g,z,rk,C,N,P,T,U,pe,raw,pc,ex,idx,hist),0,len(ex)

def _near(ft,ex,idx,g,hist):
  a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
  n=len(a)
  ids=set()
  for k in _postings(ft,g):
    ids.update(idx.get(k,()))
  if n==1:
    ids.update(idx.get((m,a[0]),()))
  elif n==2:
    for e in a:
      ids.update(idx.get((m,e,''),()))
  bonus=.25+1.65/(1+hist[m,sh,round(o,3)]/15)
  out={e:[] for e in a}
  for j in ids:
    b,bd,bg,bf,bo,ba,bs,bc,rows=ex[j]
    both=A&b
    nb=len(b)
    gap=abs(o-bo)
    ds=7.5*(n+nb-2*len(both))/(n+nb)+.37*abs(n-nb)
    ds+=7.5*gap+.86*len(an^ba)
    if gap<.002 and o:
      ds-=.42
    same=sh==bs and gap<.005
    if same:
      ds-=.73
    gb=G&bg
    ds+=3.7*(1-2*len(gb)/(len(G)+len(bg)))
    if ds>8.8:
      continue
    overlap=0.0
    err=0.0
    for e in sorted(both):
      x,y=d[e],bd[e]
      overlap+=x if x<y else y
      err+=abs(x-y)
    go=0.0
    for h in sorted(gb):
      x,y=fg[h],bf[h]
      go+=x if x<y else y
    ds+=2.3*(1-overlap)+2.7*(1-go)
    if same and gap<.002 and len(both)==n-1 and err<.005:
      ds-=bonus
    elif overlap>.96 and gap<.004:
      ds-=.42
    if ds>9.3:
      continue
    for e in both:
      x,y=d[e],bd[e]
      dist=ds+1.25*abs(x-y)+1.28*(1-(x/y if x<y else y/x))
      if o and x>=.1 and y>=.1:
        dist+=.35*min(2,abs(ctx[e][0]-bc[e][0]))-.1
      out[e].append((dist,j))
  local={}
  extras=Counter()
  used=set()
  links={}
  for e in a:
    c=Counter()
    systems=Counter()
    for i,(dist,j) in enumerate(sorted(out[e])[:80]):
      rows=ex[j][-1]
      sys=ex[j][0]
      w=math.exp(-dist)/(len(rows)*math.sqrt(1+.22*systems[sys]))
      systems[sys]+=1
      for labs,extra in rows:
        c[labs[e]]+=w
      if i<28 and w>.001:
        links.setdefault(j,[]).append((e,w))
      if j not in used:
        used.add(j)
        for labs,extra in rows:
          extras[extra]+=w
    local[e]=c
  L={}
  for j,els in links.items():
    if len(els)<2:
      continue
    rows=ex[j][-1]
    for i,(x,v) in enumerate(els):
      for e,w in els[:i]:
        k=(e,x)
        if k not in L:
          L[k]=Counter()
        c=L[k]
        b=min(2.4/len(rows),15*math.sqrt(v*w))
        for labs,extra in rows:
          l,h=labs[e],labs[x]
          c[l,h]+=b
          c[l,None]+=b
          c[None,h]+=b
          c[None,None]+=b
  return local,extras,L

def _unary(e,ft,C,N,pe,pc,local,g,rk):
  a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
  keys=_keys(e,ft)
  base=C.get(keys[0],{})
  if not base:
    return [((),0.0,1.0,1.0)]
  if len(base)==1:
    return [(min(base),0.0,1.0,1.0)]
  n0=N[keys[0]]
  c1=C.get(keys[1],{})
  n1=N.get(keys[1],0)
  prefs=[]
  for k,wt,s in zip(keys[2:],(.30,.31,.25,.14,.28,.15),(9,6,12,14,9,11)):
    if k in C:
      prefs.append((C[k],N[k],wt,s))
  weight=.79/math.sqrt(max(1,len(a)-1))
  seen=set()
  for x in a:
    if x==e:
      continue
    k=(6,e,m,x)
    h=(7,e,m,g.get(x,x))
    n=N.get(k,0)
    share=4.2/(n+10)
    if n:
      prefs.append((C[k],n,weight*(1-share),9))
    if h in C and h not in seen:
      prefs.append((C[h],N[h],weight*share,13))
      seen.add(h)
  prior={}
  prob={}
  for l in sorted(base):
    p=(c1.get(l,0)+3.0*base[l]/n0)/(n1+3.0)
    prob[l]=p
    v=math.log(p)
    for c,n,wt,s in prefs:
      u=s*p+.24
      v+=wt*math.log((c.get(l,0)+u)/(n*p+u))
    prior[l]=math.exp(v)
  zn=sum(prior.values())
  lc=local[e]
  ln=sum(lc.values())
  results=[]
  for l in prior:
    pr=prior[l]/zn
    mix=(lc[l]+.095*pr)/(ln+.095)
    score=.83*math.log(mix)+.17*math.log(pr)
    for p in l:
      if not p:
        continue
      c=pc[p]
      for x in sorted(pe[p]):
        if x in A:
          if rk.get(x,5)>rk.get(e,5):
            score-=8
        elif x!='O':
          n=c['']
          if c[x]>.7*n:
            score+=.95*math.log((n-c[x]+.45)/(n+.45))
    results.append((l,score,prob[l],pr))
  results.sort(key=lambda t:(-t[1],t[0]))
  keep=[r for r in results[:8] if r[1]>=results[0][1]-6.5]
  if '' in keep[0][0]:
    for r in results:
      if '' not in r[0]:
        if r not in keep:
          keep.append(r)
        break
  return keep

def _sg(m,e,l,p,st,T,U):
  k=(m,e,st)
  if k not in T:
    return 0.0
  u=1.4+8*p
  return math.log((T[k][l]+u)/(U[k]*p+u))

def _couplings(a,m,ch,C,N,P,T,U,pe,rk,L):
  factors={}
  sig={}
  for e in a:
    for l,z,p,pr in ch[e]:
      sig[e,l]=_style(l,e,pe)
  scale=1.0/max(1,(len(a)-1)**.72)
  for i,e in enumerate(a):
    for x in a[:i]:
      f,g=sorted((e,x))
      joint=P.get((m,f,g),{})
      near=L.get((f,g))
      k1=(6,e,m,x)
      k2=(6,x,m,e)
      c1=C.get(k1,{})
      c2=C.get(k2,{})
      n=N.get(k1,0)
      scores={}
      for l,z,p,pr in ch[e]:
        shared=tuple(q for q in l if x in pe[q])
        for h,y,b,qr in ch[x]:
          same=tuple(q for q in h if e in pe[q])
          if rk.get(e,5)==rk.get(x,5):
            diff=len(set(shared)^set(same)) if shared or same else 0
          else:
            diff=int(bool(shared) and '' not in h)
            diff+=int(bool(same) and '' not in l)
          gain=0.0
          u,v=(l,h) if e<x else (h,l)
          if n:
            obs=joint.get((u,v),0)
            exp=c1.get(l,0)*c2.get(h,0)/n
            gain=.74*math.log((obs+1.15)/(exp+1.15))
          gain+=.34*_sg(m,e,l,p,sig[x,h],T,U)
          gain+=.34*_sg(m,x,h,b,sig[e,l],T,U)
          if near:
            pp,qq=(pr,qr) if e<x else (qr,pr)
            w=near[None,None]
            obs=near[u,v]+1.6*pp*qq
            exp=(near[u,None]+1.6*pp)*(near[None,v]+1.6*qq)/(w+1.6)
            gain*=1-.48*w/(w+3)
            gain+=.87*math.log((obs+.20)/(exp+.20))
          scores[l,h]=scale*gain-4.3*diff
      factors[e,x]=scores
  return factors

def _adjust(order,labs,d,pe,raw,rk):
  cost=0.0
  for i,x in enumerate(order):
    if '' not in labs[i]:
      continue
    found=False
    exact=True
    supplied=0.0
    for j,e in enumerate(order):
      if rk.get(e,5)<=rk.get(x,5):
        continue
      for p in labs[j]:
        if x in pe[p]:
          found=True
          if len(labs[j])==1:
            supplied+=d[e]*raw[p][x]/raw[p][e]
          else:
            exact=False
    if not found:
      cost+=5.5
    elif exact and x in ('F','Cl','Br','I','S','Se','Te','P','B','Si'):
      ratio=supplied/d[x]
      if labs[i]==('',):
        cost+=min(2.1,3*abs(1-ratio))
      elif ratio>=.99:
        cost+=1.25
  return cost

def predict(state,formula):
  g,z,rk,C,N,P,T,U,pe,raw,pc,ex,idx,hist=state
  ft=_features(formula,g,z)
  a,A,d,G,fg,o,an,m,pat,ctx,sh=ft
  if not a:
    return []
  local,extras,L=_near(ft,ex,idx,g,hist)
  ch={e:_unary(e,ft,C,N,pe,pc,local,g,rk) for e in a}
  order=tuple(sorted(a,key=lambda e:(len(ch[e]),e)))
  factors=_couplings(order,m,ch,C,N,P,T,U,pe,rk,L)
  beam=[(0.0,())]
  marker=False
  for i,e in enumerate(order):
    nxt=[]
    for lab,unary,p,pr in ch[e]:
      if '' in lab:
        marker=True
      for score,labs in beam:
        v=score+unary
        for j in range(i):
          v+=factors[e,order[j]][lab,labs[j]]
        nxt.append((v,labs+(lab,)))
    nxt.sort(key=lambda row:(-row[0],row[1]))
    beam=nxt[:40]
  if marker:
    best=min(beam,key=lambda t:(_adjust(order,t[1],d,pe,raw,rk)-t[0],t[1]))
  else:
    best=beam[0]
  ans=set(p for l in best[1] for p in l if p)
  if extras:
    ext=min(extras,key=lambda k:(-extras[k],k))
    if extras[ext]>.55*sum(extras.values())+.075:
      ans.update(ext)
  return sorted(ans)
