import math
import numpy as np
from collections import defaultdict
from scipy.sparse import csr_matrix
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as md
from rdkit.Chem.rdPartialCharges import ComputeGasteigerCharges

def _centers(z,h,ar,ch,adj):
  kinds = []
  for i,e in enumerate(z):
    multiple = [z[j] for j,b in adj[i] if b >= 2]
    side = [j for j,b in adj[i] if b < 2]
    oxy = [j for j in side if z[j] == 8]
    nit = [j for j in side if z[j] == 7]
    k = ""
    if e == 6:
      if 8 in multiple:
        if nit:
          k = "carbamate" if oxy else "amide"
        elif oxy:
          k = "acid" if any(h[j] for j in oxy) else "ester"
        elif any(z[j] == 16 for j in side):
          k = "thioester"
        else:
          k = "aldehyde" if h[i] else "ketone"
      elif 16 in multiple:
        k = "thiocarbonyl"
      elif 7 in multiple:
        k = "cyano" if any(b == 3 for j,b in adj[i]) else "imine"
      elif ar[i]:
        k = "arC"
      elif multiple:
        k = "alkyne" if any(b == 3 for j,b in adj[i]) else "alkene"
      else:
        k = "alkyl"
    elif e == 7:
      no = sum(z[j] == 8 for j,b in adj[i])
      if no >= 2 and (ch[i] > 0 or 8 in multiple):
        k = "nitro"
      elif ch[i] > 0 and no:
        k = "Noxide"
      elif 8 in multiple:
        k = "nitroso"
    elif e == 16:
      so = multiple.count(8)
      so += sum(z[j] == 8 and ch[j] < 0 for j in side)
      if so >= 2:
        k = "sulfonyl"
      elif so:
        k = "sulfoxide"
      elif ar[i]:
        k = "arS"
    elif e == 15:
      k = "thiophosphate" if 16 in multiple else "phosphoryl"
    kinds.append(k)
  return kinds

def _site(i,z,h,ar,ch,adj,kinds):
  e = z[i]
  nbr = [j for j,b in adj[i]]
  near = [kinds[j] for j in nbr]
  aromatic = any(ar[j] for j in nbr)
  double = any(b == 2 for j,b in adj[i])
  triple = any(b == 3 for j,b in adj[i])
  if e == 8:
    if "nitro" in near:
      return "nitroO",0.,.15,.41
    if "Noxide" in near:
      return "oxideO",0.,.89,1.0
    if "nitroso" in near:
      return "nitrosoO",0.,.39,.72
    if "sulfonyl" in near or "sulfoxide" in near:
      if double or ch[i] < 0:
        if "sulfoxide" in near:
          return "sulfoxideO",0.,.86,.98
        return "sulfonylO",0.,.43,.70
      return "sulfonateO",.55 if h[i] else 0.,.12,.12
    if "phosphoryl" in near or "thiophosphate" in near:
      if double or ch[i] < 0:
        return "phosphorylO",0.,.78,.95
      return "phosphateO",.58 if h[i] else 0.,.075,.08
    if double:
      if "amide" in near:
        return "amideO",0.,.74,.88
      if "carbamate" in near:
        return "carbamateO",0.,.58,.78
      if "ester" in near:
        return "esterO",0.,.41,.55
      if "acid" in near:
        return "acidO",0.,.40,.51
      if "aldehyde" in near:
        return "aldehydeO",0.,.44,.63
      return "carbonylO",0.,.51,.67
    if h[i]:
      if "acid" in near:
        return "acidOH",.63,.055,.12
      if aromatic:
        return "phenol",.61,.30,.30
      if any(z[j] == 7 for j in nbr):
        return "NOH",.46,.37,.35
      return "alcohol",.39,.49,.40
    if ar[i]:
      return "arO",0.,.24,.21
    if "ester" in near or "carbamate" in near:
      return "esterBridge",0.,.065,.07
    if any(z[j] == 8 for j in nbr):
      return "peroxide",0.,.25,.23
    if aromatic:
      return "arylEther",0.,.34,.24
    return "ether",0.,.46,.31
  if e == 7:
    if kinds[i]:
      return kinds[i],0.,0.,0.
    if triple:
      return "nitrile",0.,.34,.84
    acyl = sum(k in ("amide","carbamate","thiocarbonyl") for k in near)
    if acyl:
      donor = (.57 if h[i] >= 2 else .43) if h[i] else 0.
      if acyl > 1:
        return "imideN",donor,0.,.035
      return "amideN",donor,.015,.055
    if "sulfonyl" in near or "phosphoryl" in near:
      return "sulfonamideN",.51 if h[i] else 0.,.04,.08
    if ar[i]:
      if h[i] or len(nbr) >= 3:
        return "pyrroleN",.43 if h[i] else 0.,.07,.25
      return "pyridineN",0.,.54,.36
    if double:
      return "imineN",.25 if h[i] else 0.,.48,.50
    if aromatic:
      d = .30 if h[i] >= 2 else (.23 if h[i] else 0.)
      return "anilineN",d,.39,.24
    d = .23 if h[i] >= 2 else (.15 if h[i] else 0.)
    return "amine",d,.70,.21
  if e == 16:
    if kinds[i] in ("sulfonyl","sulfoxide"):
      return kinds[i],0.,0.,0.
    if "thiophosphate" in near and double:
      return "phosphorusS",0.,.32,.48
    if double:
      return "thione",0.,.37,.44
    if ar[i]:
      return "arS",0.,.13,.12
    if h[i]:
      return "thiol",.10,.18,.22
    if "phosphoryl" in near or "thiophosphate" in near:
      return "phosphorusBridgeS",0.,.14,.15
    return "sulfide",0.,.31,.23
  if e == 6 or e == 15:
    return kinds[i],0.,0.,0.
  return str(e),0.,0.,0.

def _conjugation(mol,role,ar,h,z,adj,dist,f):
  sources = {"anilineN":1.,"amine":.90,"pyrroleN":.52,
             "amideN":.28,"imideN":.10}
  sinks = {"amideO":1.,"carbonylO":1.,"aldehydeO":1.,
           "carbamateO":.65,"esterO":.60,"acidO":.54,
           "pyridineN":.60,"imineN":.64,"nitrile":.58}
  channels = []
  sink_power = defaultdict(float)
  for i,src in enumerate(role):
    if src not in sources:
      continue
    paths = []
    for j,dst in enumerate(role):
      if dst not in sinks:
        continue
      d = int(dist[i,j])
      if d not in (2,4,6):
        continue
      path = Chem.GetShortestPath(mol,i,j)
      if not all(mol.GetBondBetweenAtoms(a,b).GetIsConjugated()
                 for a,b in zip(path,path[1:])):
        continue
      core = path[-2]
      if d == 2:
        if z[j] == 8:
          if not ar[core] or not ar[i]:
            continue
          strength = .30 if src == "amideN" else .07
          rivals = sum(z[k] == 7 for k,b in adj[core])
          strength /= max(1,rivals)
        else:
          strength = .27 * sources[src]
      else:
        if any(z[k] not in (6,7) for k in path[1:-1]):
          continue
        strength = (.55 if d == 4 else .27) * sources[src]
        if not ar[core]:
          strength *= .68
        if z[j] == 8 and not ar[core]:
          strength *= .89
        if any(z[k] == 7 for k in path[1:-1]):
          strength *= .74
      rigidity = sum(ar[k] for k in path[1:-1])
      strength *= sinks[dst] * math.sqrt(1. + rigidity)
      paths.append((j,d,strength))
    if paths:
      sharing = math.sqrt(len(paths))
      for j,d,strength in paths:
        u = strength / sharing
        sink_power[j] += u
        channels.append((i,j,d,u))
  transfer = 0.
  donated = 0.
  for i,j,d,u in channels:
    coupled = min(1.5,max(0.,sink_power[j]-u))
    response = u * (1. + .80 * coupled)
    transfer += response
    donated += response * int(h[i] > 0)
    f["pi"+str(d)] += .42 * u
  extra = .055 * transfer
  for i,src in enumerate(role):
    if src != "alkene":
      continue
    alkyl = sum(role[t] == "alkyl" for t,b in adj[i])
    for j,b in adj[i]:
      if b != 2 or role[j] != "alkene":
        continue
      for c,v in adj[j]:
        if v != 1 or ar[c] or z[c] != 6:
          continue
        locked = int(mol.GetBondBetweenAtoms(j,c).IsInRing())
        for a,u in adj[c]:
          if u >= 2 and role[a] in sinks:
            extra += .13*(1.+.5*alkyl)*math.sqrt(1.+locked)*sinks[role[a]]
  return transfer,donated,extra

def _occlusion(mol,z,ar,adj,donor,accept,h):
  loss = [0.] * len(z)
  radii = {9:.37,17:.83,35:.96,53:1.}
  size = []
  for i,e in enumerate(z):
    u = .72 + .23 * (len(adj[i])-1)
    if ar[i]:
      u = .76
    elif e != 6 or any(b != 1. for j,b in adj[i]):
      u = min(1.,u)
    size.append(radii.get(e,u))
  shared = 0.
  for cycle in mol.GetRingInfo().AtomRings():
    if not all(ar[i] for i in cycle):
      continue
    outer = [[j for j,b in adj[i] if j not in cycle] for i in cycle]
    volume = [max((size[j] for j in group),default=0.) for group in outer]
    sites = {i for k,i in enumerate(cycle) if not outer[k]}
    for group in outer:
      for i in group:
        if not ar[i]:
          sites.add(i)
          for j,b in adj[i]:
            if b >= 2 and not ar[j]:
              sites.add(j)
    demand = sum(donor[j]+accept[j] for j in sorted(sites))
    spare = len(cycle)-sum(volume)
    excess = demand-spare
    shared += min(.45*demand,.5*(excess+math.sqrt(excess*excess+.08*demand)))
    for k,center in enumerate(cycle):
      nxt = (k+1)%len(cycle)
      a,b = volume[k-1],volume[nxt]
      flank = outer[k-1]+outer[nxt]
      halogen = max((radii.get(z[j],0.) for j in flank),default=0.)
      for i in outer[k]:
        if ar[i] or not (donor[i] or accept[i]):
          continue
        order = mol.GetBondBetweenAtoms(i,center).GetBondTypeAsDouble()
        cross = sum(donor[i]*accept[j]+.45*accept[i]*donor[j]
                    for j in flank if j != i)
        contact = min(1.,4.*cross)*(.5+.5*min(a,b))
        blocked = .025*(a+b)+.35*a*b+.12*contact
        blocked += halogen*donor[i]**2*(1.-.8*min(1.,a,b))/max(1,h[i])
        loss[i] = max(loss[i],min(.65,blocked/max(1.,order)))
  return shared + sum(u*(d+a) for u,d,a in zip(loss,donor,accept))

def _vicinal(atoms,bonds,z,h,role,dip):
  orient = {}
  for i,atom in enumerate(atoms):
    tag = int(atom.GetChiralTag())
    if tag not in (1,2) or z[i] != 6 or h[i] != 1:
      continue
    ns = [a.GetIdx() for a in atom.GetNeighbors()]
    if len(ns) != 3 or sum(z[j] == 6 for j in ns) != 2:
      continue
    for k,j in enumerate(ns):
      if role[j] == "alcohol":
        p = (3-2*tag)*math.sqrt(.60*dip[j])
        orient[i,ns[(k+1)%3]] = p
        orient[i,ns[k-1]] = -p
  return -sum(orient.get((i,j),0.)*orient.get((j,i),0.)
              for i,j,b,c in bonds)

def _features(smiles):
  mol = Chem.MolFromSmiles(smiles)
  atoms = list(mol.GetAtoms())
  n = len(atoms)
  z = [a.GetAtomicNum() for a in atoms]
  h = [a.GetTotalNumHs() for a in atoms]
  ar = [int(a.GetIsAromatic()) for a in atoms]
  ring = [int(a.IsInRing()) for a in atoms]
  ch = [a.GetFormalCharge() for a in atoms]
  adj = [[] for i in range(n)]
  bonds = []
  for bond in mol.GetBonds():
    i = bond.GetBeginAtomIdx()
    j = bond.GetEndAtomIdx()
    b = bond.GetBondTypeAsDouble()
    adj[i].append((j,b))
    adj[j].append((i,b))
    bonds.append((i,j,b,int(bond.GetIsConjugated())))
  deg = [len(nb) for nb in adj]
  kinds = _centers(z,h,ar,ch,adj)
  sites = [_site(i,z,h,ar,ch,adj,kinds) for i in range(n)]
  role = [s[0] for s in sites]
  donor = [s[1] for s in sites]
  accept = [s[2] for s in sites]
  dip = [s[3] for s in sites]
  pol = [d+a+.60*v for k,d,a,v in sites]
  total = sum(pol)
  halo = [e in (9,17,35,53) for e in z]
  nhal = sum(halo)
  dist = Chem.GetDistanceMatrix(mol)
  f = defaultdict(float)
  g = defaultdict(float)
  transfer,donated,extra = _conjugation(mol,role,ar,h,z,adj,dist,f)
  crowding = max(0.,total-1.1-.35*min(total,transfer))
  damp = 1./math.sqrt(1.+.255*crowding)
  intrinsic = total*damp
  stereo = _vicinal(atoms,bonds,z,h,role,dip)
  shield = damp*(_occlusion(mol,z,ar,adj,donor,accept,h)+stereo-extra)
  lp,mr = md.CalcCrippenDescriptors(mol)
  psa = md.CalcTPSA(mol)
  asa = md.CalcLabuteASA(mol)
  nr = md.CalcNumRings(mol)
  na = md.CalcNumAromaticRings(mol)
  rot = md.CalcNumRotatableBonds(mol)
  hba = md.CalcNumHBA(mol)
  hbd = md.CalcNumHBD(mol)
  sp3 = md.CalcFractionCSP3(mol)
  da = sum(donor)+.12*donated
  ba = sum(accept)+.20*transfer
  dp = sum(dip)+1.16*transfer
  total += .896*transfer+.12*donated
  raw = [
    1.15*lp,.031*mr,.021*asa,.052*psa,
    .48*hba,.55*hbd,.36*sp3,.17*rot,
    .61*nr,.73*na,.11*sum(h),.16*n,
    .22*sum(ar),.17*sum(ring),.40*math.log1p(n),
    4.4*total*damp,1.1*total,2.9*da*damp,
    2.7*ba*damp,1.65*dp*damp,
    .74*da,.68*ba,.43*dp,
    1.25*total/math.sqrt(n),.70*da*ba/(1.+total),
    .60*total*lp/(2.+n),.39*math.sqrt(total),
    .55*min(1.,total),.28*math.sqrt(nhal),
    .35*sum(abs(v) for v in ch)
  ]
  for k,v in enumerate(raw):
    f["M"+str(k)] = v
  ComputeGasteigerCharges(mol)
  qa,qh = [],[]
  for a in atoms:
    u = float(a.GetProp("_GasteigerCharge"))
    v = float(a.GetProp("_GasteigerHCharge"))
    qa.append(u if math.isfinite(u) else 0.)
    qh.append(v if math.isfinite(v) else 0.)
  net = [u+v for u,v in zip(qa,qh)]
  electro = sum(u*u for u in net)
  f["q2"] = 3.3*sum(u*u for u in qa)
  f["qh2"] = 7.*sum(qh[i]**2/max(1,h[i]) for i in range(n))
  f["qabs"] = .85*sum(abs(u) for u in qa)
  f["qgroup"] = 1.55*sum(abs(u) for u in net)
  f["qmin"] = 2.4*min(qa)
  f["qmax"] = 2.4*max(qa)
  f["qhmax"] = 4.*max(qh[i]/max(1,h[i]) for i in range(n))
  elem = [str(e)+("a" if ar[i] else "") for i,e in enumerate(z)]
  basic = [elem[i]+"h"+str(h[i])+"d"+str(deg[i])
           +"r"+str(ring[i])+"q"+str(ch[i]) for i in range(n)]
  edge = {1.:"-",1.5:":",2.:"=",3.:"#"}
  first = []
  for i in range(n):
    branch = sorted(edge.get(b,"~")+basic[j] for j,b in adj[i])
    first.append(basic[i]+"("+",".join(branch)+")")
  second = []
  for i in range(n):
    branch = sorted(edge.get(b,"~")+first[j] for j,b in adj[i])
    second.append(basic[i]+"["+",".join(branch)+"]")
  for i,e in enumerate(z):
    carbon = e == 6
    w = .33 if carbon else (.62 if halo[i] else 1.)
    a = damp if pol[i] else 1.
    ew = .20 if carbon else (.52 if halo[i] else .76)
    f["E"+str(e)] += ew
    f["A"+elem[i]] += .35*w
    f["B"+basic[i]] += .44*w*a
    f["R"+role[i]] += (.30 if carbon else .92)*a
    f["H"+role[i]+str(h[i])] += .49*w*a
    f["G"+role[i]+str(ring[i])] += .27*w*a
    f["F"+first[i]] += .39*w*a
    f["S"+second[i]] += .215*w*a
    nbr_role = sorted(edge.get(b,"~")+role[j] for j,b in adj[i])
    f["N"+role[i]+"/"+",".join(nbr_role)] += .33*w*a
    f["Q"+role[i]] += 1.1*w*qa[i]*a
    f["U"+role[i]] += 1.65*w*qh[i]*a
    g["r"+role[i]] += .72*w
    g["b"+basic[i]] += .77*w
    g["f"+first[i]] += w
    g["s"+second[i]] += .70*w
    if carbon:
      hx = sum(halo[j] for j,b in adj[i])
      if hx:
        f["halC"+str(hx)+str(ar[i])] += .54
        f["halcenter"] += .43
        f["halH"] += .15*h[i]
        f["halmulti"] += .29*max(0,hx-1)
      if deg[i] >= 3:
        f["branch"+str(deg[i])+str(ar[i])] += .22
      continue
    around = [0.,0.,0.]
    branch = 0.
    withdrawing = 0.
    for j in range(n):
      d = int(dist[i,j])
      if 1 <= d <= 3:
        around[d-1] += 1.
        if d <= 2:
          branch += max(0,deg[j]-2)/d
        if halo[j] or z[j] in (7,8):
          withdrawing += 1./(d*d)
    for r,count in enumerate(around):
      u = (.24,.16,.085)[r]*count
      f["shell"+str(r)+role[i]] += u*w*a
      f["shieldD"+str(r)] += 1.5*u*donor[i]
      f["shieldA"+str(r)] += 1.3*u*accept[i]
    f["branchD"] += .50*donor[i]*branch
    f["branchA"] += .46*accept[i]*branch
    f["EWd"] += 1.2*donor[i]*withdrawing
    f["EWa"] += .90*accept[i]*withdrawing
    f["EW"+role[i]] += .37*withdrawing*w
    f["donorCharge"] += 5.*donor[i]*qh[i]/max(1,h[i])
    f["baseCharge"] += 2.5*accept[i]*qa[i]
  for i,j,b,conjugated in bonds:
    sign = edge.get(b,"~")
    pair = sign.join(sorted((elem[i],elem[j])))
    w = .32 if z[i] == z[j] == 6 else 1.
    f["bond"+pair] += .46*w
    f["conj"+pair+str(conjugated)] += .23*w
    f["bondrole"+sign.join(sorted((role[i],role[j])))] += .31*w
    f["bondpolar"] += .87*abs(qa[i]-qa[j])
    f["bondpolar2"] += 1.8*(qa[i]-qa[j])**2
    if b >= 2:
      f["multiple"+str(b)] += .46
  proximity = 0.
  for i in range(n):
    for j in range(i):
      d = int(dist[i,j])
      if d < 1 or d > 20:
        continue
      electro += 2.*net[i]*net[j]/(1.+1.4*d)
      if d < 2 or d > 8 or z[i] == 6 or z[j] == 6:
        continue
      t = str(min(d,6))
      pair = "/".join(sorted((elem[i],elem[j])))
      rp = "/".join(sorted((role[i],role[j])))
      w = 1./math.sqrt(max(1.,d-1.))
      if halo[i] and halo[j]:
        w *= .53
      elif halo[i] or halo[j]:
        w *= .74
      f["pair"+t+pair] += .38*w
      f["rolepair"+t+rp] += .41*w
      f["near"+rp] += .28*w
      g["p"+t+pair] += .54*w
      f["pq"+t] += 2.*net[i]*net[j]
      if not pol[i] or not pol[j]:
        continue
      cross = donor[i]*accept[j]+donor[j]*accept[i]
      pp = pol[i]*pol[j]
      proximity += pp/d
      f["polar"+t] += .59*pp*damp
      f["DA"+t] += 1.25*cross*damp
      f["AA"+t] += .90*accept[i]*accept[j]*damp
      f["DD"+t] += 1.1*donor[i]*donor[j]*damp
      if cross > .025 and 3 <= d <= 6:
        path = Chem.GetShortestPath(mol,i,j)
        rigid = sum(ring[k] for k in path[1:-1])
        aromatic = sum(ar[k] for k in path[1:-1])
        strength = min(1.,4.*cross)
        f["hb"+t] += .53*strength
        if rigid >= 2:
          f["rigidhb"+t] += .68*strength
        if aromatic == 2:
          f["orthohb"+t] += 1.03*strength
          f["orthohb"] += .68*strength
  f["proximity"] = .80*proximity*damp
  f["electro"] = 4.1*electro
  f["electroRoot"] = 2.5*math.sqrt(max(0.,electro))
  v = [
    .12*n,.30*lp,.024*mr,.012*asa,.018*psa,
    .30*nr,.35*na,.15*rot,.42*sp3,
    .35*hba,.43*hbd,.73*da,.62*ba,.41*dp,
    .31*nhal,.18*z.count(8),.22*z.count(7),
    .26*z.count(16),.15*sum(ar),.82*electro,
    .42*min(1.,proximity)
  ]
  scale = .27+.23*math.sqrt(min(4.,total))+.043*math.sqrt(nhal)
  return f,g,v,scale,intrinsic,shield

def _matrix(rows,field,vocab):
  fitting = vocab is None
  if fitting:
    vocab = {}
  values,columns,starts = [],[],[0]
  for row in rows:
    for key,value in row[field].items():
      if value == 0.:
        continue
      if fitting:
        idx = vocab.setdefault(key,len(vocab))
      else:
        idx = vocab.get(key)
        if idx is None:
          continue
      columns.append(idx)
      values.append(value)
    starts.append(len(values))
  mat = csr_matrix((np.asarray(values,dtype=float),
                    np.asarray(columns,dtype=np.int32),
                    np.asarray(starts,dtype=np.int32)),
                   shape=(len(rows),len(vocab)))
  mat.sort_indices()
  return mat,vocab

def _encode(x,vocab=None):
  rows = [_features(s) for s in x]
  f,vf = _matrix(rows,0,None if vocab is None else vocab[0])
  g,vg = _matrix(rows,1,None if vocab is None else vocab[1])
  vec = np.asarray([r[2] for r in rows],dtype=float)
  amp = np.asarray([r[3] for r in rows],dtype=float)
  norm = np.asarray([sum(v*v for v in r[1].values()) for r in rows])
  polar = np.asarray([r[4] for r in rows],dtype=float)
  shield = np.asarray([r[5] for r in rows],dtype=float)
  return (f,g,vec,amp,norm),(vf,vg),polar,shield

def _kernel(left,right):
  f,g,x,a,u = left
  h,j,y,b,v = right
  linear = (f @ h.T).toarray()
  dot = (g @ j.T).toarray()
  sim = dot/np.maximum(1.e-12,u[:,None]+v[None,:]-dot)
  dist = (np.sum(x*x,axis=1)[:,None]
          +np.sum(y*y,axis=1)[None,:]-2.*(x @ y.T))
  smooth = 1./(1.+.5*np.maximum(0.,dist))**2
  return linear+(a[:,None]*b[None,:])*(.83*smooth+.73*sim+.24*sim*smooth)

def _buffers(mat):
  return mat.data.copy(),mat.indices.copy(),mat.indptr.copy()

def fit(x,y):
  pairs = sorted((s,float(t)) for s,t in zip(x,y))
  names,targets,counts = [],[],[]
  for s,t in pairs:
    if names and s == names[-1]:
      targets[-1] += t
      counts[-1] += 1
    else:
      names.append(s)
      targets.append(t)
      counts.append(1)
  n = len(names)
  counts = np.asarray(counts,dtype=float)
  targets = np.asarray(targets,dtype=float)/counts
  train,vocab,polar,shield = _encode(names)
  k = _kernel(train,train)
  k = .5*(k+k.T)
  direction = polar-polar.mean()
  direction /= max(1.e-8,float(direction @ direction))
  projected = direction @ k
  k -= np.outer(shield,projected)
  k -= np.outer(k @ direction,shield)
  k = .5*(k+k.T)
  k[np.diag_indices(n)] += .25**2/counts
  rhs = np.column_stack((targets,np.ones(n)))
  solved = np.linalg.solve(k,rhs)
  bias = float(solved[:,0].sum()/solved[:,1].sum())
  dual = solved[:,0]-bias*solved[:,1]
  weights = dual-direction*float(shield @ dual)
  slope = float(projected @ weights)
  f,g,vec,amp,norm = train
  state = (vocab,_buffers(f),_buffers(g),vec,amp,norm,weights,bias,slope)
  return state,n+2,n

def predict(state,x):
  if len(x) == 0:
    return np.empty(0,dtype=float)
  vocab,fb,gb,vec,amp,norm,weights,bias,slope = state
  n = len(weights)
  f = csr_matrix(fb,shape=(n,len(vocab[0])))
  g = csr_matrix(gb,shape=(n,len(vocab[1])))
  train = (f,g,vec,amp,norm)
  test,unused,polar,shield = _encode(x,vocab)
  result = _kernel(test,train) @ weights+bias-shield*slope
  return np.asarray(result,dtype=float)
