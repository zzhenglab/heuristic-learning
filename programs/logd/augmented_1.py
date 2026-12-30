import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.utils.fixes import threadpool_limits
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import rdPartialCharges

_PAT = """
[O;H1,-1]-[C,S,P](=O)
[nH,n-]1nnnc1
[nH,n-]1nncn1
[N;H1,-1]([C,S](=O))[C,S](=O)
[CX3](=[NX2,NX3+])-[NX3]
[nH0]1~[#6]~[#7]~[#6]~[#6]1
n1ccc([NX3;!$(N-[C,S,P]=[O,S])])cc1
n1c([NX3;!$(N-[C,S,P]=[O,S])])cccc1
[O;H1]-c
[O;H1]-[CX4]
[N;H1,H2]-S(=O)=O
[NX3]-[CX3](=O)
[N;H1,H2]-c
[OX2H0]([#6])[#6]
[nH]
[nH0]
[NX3]-c
[CX2]#[NX1]
[CX3](=O)[OX2H0]
[a]-[a]
[CH3]
[CH2]
F-[CX4]
F-c
[CX4](F)(F)F
[CX3](=O)
[S](=O)=O
[N;H1,H2]-[CX4]
[O;H0]-c
[cH]
[NX3]-[CX3](=O)-[NX3]
[N;X3]-[C;X4]-[C;X4]-[O,N,F]
[N;X3]-[C;X4]-[c]
[N]-[O;H0,H1]
[N;H1,H2]-[CX3](=[N,S])
[N;H1,H2]-[CX3](=O)
[S](=O)(=O)-[N;H1]-c
[N;H2]-[CX4;H2]
[N;H1,H2]-[N]
a-[N;H1]-a
[O;H1]-a:a-[O,N]
[nH0]:c-[N;H1,H2]
[N;H2]
[N;H1]
[CX3](=[N]-O)-[N]
[N;H1,H2]-[CX4]-[CX3](=O)
[N;H0;X3]-[CX4]-[CX3](=O)
[O;H1]-[CX4]-[CX4]-[O,N]
[O;H1,-1]-[CX3](=O)-c
[O;H1,-1]-[CX3](=O)-[CX4]-[O,N,F,Cl]
[O;H1,-1]-[P,S](=O)
[O;H1,-1]-[CX3](=O)-[CH2]-[CH2]
[CH2;!R]-[CH2;!R]
[CH2;!R]-[CH2;!R]-[CH2;!R]
[SX2]([#6])[#6]
[CX4]-c
[CX4;!R]-[CX4;!R]
[OX2]([CX4])c
S(=O)(=O)-[N;H1,-1]-[C,S](=O)
S(=O)(=O)-[N;H1]-c:[nH0]
S(=O)(=O)-[N;H1]-c:[s,o]
S(=O)(=O)-[N;H1]-c:a:a:[nH0]
S(=O)(=O)-[N;H1]-c:a:[nH0]
[N;H1]-S(=O)(=O)-C(F)(F)F
[O,N;H1,H2]-c:c-[C,S,N+](=[O,S,N])
[N;H1,H2]-C(=O)-c:[nH0]
[N;H1,H2]-C(=O)-c:c-[O,N;H0]
[O,N;H1,H2]-c:c-[O,N;H0]
[nH0]:c-[N;H1]-C(=O)
a-[N;H1]-c:c-C(=O)
[N;H2]-C(=O)-c:[nH0]
N1CCNCC1
N1CCOCC1
N1CCCC1
N1CCCCC1
N1CCN(-a)CC1
[CH3]-N1CCNCC1
""".split()
_Q = tuple(Chem.MolFromSmarts(s) for s in _PAT)
_W = 65537
_BITS = 4096
_SP3 = Chem.HybridizationType.SP3

def _clean(x):
  return np.nan_to_num(np.asarray(x,dtype=float),nan=0.,posinf=0.,neginf=0.)

def _mol(s):
  m = Chem.MolFromSmiles(s)
  if m is None or not m.GetNumHeavyAtoms():
    return Chem.MolFromSmiles("CC")
  if "." in s:
    m = max(Chem.GetMolFrags(m,asMols=True),
            key=lambda f:(f.GetNumHeavyAtoms(),Chem.MolToSmiles(f)))
  return m

def _basicity(atoms):
  vals = []
  kinds = [0,0,0,0]
  nr = 0
  for a in atoms:
    if a.GetAtomicNum()!=7 or a.GetIsAromatic():
      continue
    ns = list(a.GetNeighbors())
    d = len(ns)
    if not d or d>4 or a.GetFormalCharge()<0:
      continue
    if d==4 and a.GetFormalCharge()>0:
      kinds[3] += 1
      vals.append(3.8)
      continue
    if d>3 or any(b.GetAtomicNum()!=6 or b.GetHybridization()!=_SP3 for b in ns):
      continue
    kinds[d-1] += 1
    ring = int(a.IsInRing())
    nr += ring
    pk = (0.,10.22,10.58,9.77)[d]+.28*ring
    for b in ns:
      for c in b.GetNeighbors():
        if c.GetIdx()==a.GetIdx():
          continue
        z = c.GetAtomicNum()
        if z!=6:
          pk -= 2. if z in (7,8,9) else 1.35
        elif c.GetIsAromatic():
          pk -= .78
        elif c.GetHybridization()!=_SP3:
          pk -= 1.85 if any(e.GetAtomicNum() in (7,8,16)
                            for e in c.GetNeighbors()) else .65
        else:
          for e in c.GetNeighbors():
            z = e.GetAtomicNum()
            if e.GetIdx()!=b.GetIdx() and z!=6:
              pk -= .74 if z==7 else 1.14 if z in (8,9) else .5
    vals.append(float(np.log10(1.+10.**(pk-7.4))))
  vals.sort(reverse=True)
  return kinds+[nr,len(vals),sum(vals)]+(vals+[0.,0.])[:2]

def _spacing(dm,atoms,z):
  pol = [i for i,v in enumerate(z) if v in (7,8,16)]
  carb = [i for i,v in enumerate(z) if v==6]
  if not pol:
    return [0.]*7+[len(carb),len(carb),5.,5.]
  donors = [i for i in pol if atoms[i].GetTotalNumHs()>0]
  accept = [i for i in pol if atoms[i].GetTotalNumHs()==0
            and atoms[i].GetFormalCharge()<=0]
  nh = sum(atoms[i].GetTotalNumHs() for i in donors)
  pp = dm[np.ix_(pol,pol)]
  short = np.count_nonzero((pp>0)&(pp<3))*.5
  mid = np.count_nonzero((pp>=3)&(pp<=5))*.5
  far = np.count_nonzero(pp>5)*.5
  internal = 0
  if donors and accept:
    da = dm[np.ix_(donors,accept)]
    internal = np.count_nonzero(np.any((da>=3)&(da<=5),axis=1))
  tail = [0.]*4
  if carb:
    v = dm[np.ix_(carb,pol)].min(axis=1)
    tail = [(v>2).sum(),(v>3).sum(),v.mean(),v.max()]
  return [nh,len(donors),internal,len(donors)-internal,short,mid,far]+tail

def _electro(m,dm,atoms,z):
  rdPartialCharges.ComputeGasteigerCharges(m)
  g = _clean([float(a.GetProp("_GasteigerCharge")) for a in atoms])
  gh = _clean([float(a.GetProp("_GasteigerHCharge")) for a in atoms])
  z = np.asarray(z)
  nh = np.array([a.GetTotalNumHs() for a in atoms])
  deg = np.maximum(1.,[a.GetDegree() for a in atoms])
  table = Chem.GetPeriodicTable()
  outer = np.array([table.GetNOuterElecs(int(v)) for v in z])
  period = np.where(z<=10,2.,np.where(z<=18,3.,np.where(z<=36,4.,5.)))
  u = (1.+(2./period)**2*(outer-nh))/deg
  estate = u+np.sum((u[:,None]-u[None,:])/(dm+1.)**2,axis=1)
  hydrogen = gh/np.maximum(nh,1)
  out = [np.abs(g).sum(),np.abs(g).mean(),g@g,gh.sum(),gh@gh,
         hydrogen.max(),estate.max(),estate.min()]
  sp3 = np.array([a.GetHybridization()==_SP3 for a in atoms])
  for mask in (z==7,z==8,((z==7)|(z==8))&(nh>0),(z==7)&sp3):
    if mask.any():
      c,e = g[mask],estate[mask]
      out.extend([10*c.min(),10*c.max(),10*c.mean(),
                  e.min(),e.max(),10*hydrogen[mask].max()])
    else:
      out.extend([0.]*6)
  return out

def _desc(m):
  p = [len(m.GetSubstructMatches(q)) for q in _Q]
  atoms = list(m.GetAtoms())
  b = _basicity(atoms)
  z = [a.GetAtomicNum() for a in atoms]
  dm = Chem.GetDistanceMatrix(m)
  spacing = _spacing(dm,atoms,z)
  electro = _electro(m,dm,atoms,z)
  elem = [z.count(v) for v in (6,7,8,9,15,16,17,35,53)]
  h = max(1,m.GetNumHeavyAtoms())
  charge = Chem.GetFormalCharge(m)
  lp,mr = rd.CalcCrippenDescriptors(m)
  area = rd.CalcLabuteASA(m)
  t = rd.CalcTPSA(m)
  ts = rd.CalcTPSA(m,True,True)
  don = rd.CalcNumHBD(m)
  acc = rd.CalcNumHBA(m)
  rot = rd.CalcNumRotatableBonds(m)
  ar = rd.CalcNumAromaticRings(m)
  fsp = rd.CalcFractionCSP3(m)
  rings = rd.CalcNumRings(m)
  arom = sum(a.GetIsAromatic() for a in atoms)
  acid = 3.05*min(1,p[0])+.85*max(0,p[0]-1)
  acid += 2.55*min(1,p[1]+p[2])+.8*min(1,p[3])
  acid += .18*min(1,p[48])+.55*min(1,p[49])+.6*min(1,p[50])
  sulf = 0.
  if p[36]:
    drive = -1.15+1.2*p[59]+p[60]+.95*p[61]+.5*p[62]
    sulf = float(np.log10(1.+10.**min(2.7,drive)))
  acid += sulf+1.45*min(1,p[58])+1.35*min(1,p[63])
  acid = max(acid,2.8*int(charge<0))
  other = max(3.35*int(p[4]>0),.38*int(p[5]>0),
              1.25*int(p[6]>0),.3*int(p[7]>0))
  second = min(b[7],other)
  base = max(b[7],other,2.5*int(charge>0))+.28*b[8]+.46*second
  both = min(base,acid)
  mask = (.56*min(1,p[64])+.36*min(1,p[65])+.42*min(1,p[66])
          +.18*min(1,p[67])-.24*min(1,p[69])-.15*min(1,p[70]))
  mask = min(1.15,max(0.,mask))*(.5+.5*10.**(-max(base,acid)))
  adj = lp-.70*base-.78*acid+.30*both+.8*mask
  alt = lp-base-acid
  a2 = .80*lp-.58*base-.65*acid-.12*don+.35
  ion = min(1.,(base+acid)/1.5)
  flex = min(1.,max(0.,rot-4.)/6.)
  excess = max(0.,lp-4.8)*flex
  radial = dm.mean(axis=1)
  mean = float(radial.mean())
  diam = float(dm.max())
  sites = [i for i,a in enumerate(atoms) if
           (z[i] in (7,8,16) and a.GetTotalNumHs()) or a.GetFormalCharge()
           or (z[i]==7 and a.GetHybridization()==_SP3)]
  reach = float(radial[sites].max()) if sites else mean
  edge = max(0.,reach-mean)
  amph = min(1.,edge/4.)*ion*excess
  prior = (.80*lp-.59*base-.70*acid+.19*both-.16*don-.035*acc+.53+mask
           -.10*ion*max(0.,don-3.)-.0055*(ts-t)-.23*excess-.23*amph)
  prior += .5*max(-1.-prior,0.)-.64*max(prior-3.7,0.)
  prior = min(5.,max(-2.,prior))
  polar = t/max(area,1.)
  x = [
    lp,adj,alt,a2,prior,min(4.4,max(-1.,adj)),min(5.,max(0.,lp)),
    max(0.,lp-4.),max(0.,adj-3.5),min(0.,adj),
    acid,base,both,base+acid,charge,abs(charge),
    h,rd.CalcExactMolWt(m),mr,area,t,don,acc,rot,
    ar,fsp,rings,arom,polar,t/h,lp/h,mr/h,
    arom/h,(h-elem[0])/h,acc/h,don/h,rot/h,
    elem[0]-1.5*(elem[1]+elem[2]),elem[3]+sum(elem[6:]),h-elem[0],
    rd.CalcNumAromaticHeterocycles(m),rd.CalcNumAliphaticHeterocycles(m),
    rd.CalcNumSaturatedRings(m),rd.CalcNumAmideBonds(m),
    max(0.,don-2.),max(0.,t-105.),max(0.,acc-5.),don*acc/h,ion*don,
    ion*t/50.,ion*lp,ion*h/20.,max(0.,1.-prior),max(0.,prior-3.),
    (t+15.*don)/h,lp-.012*t-.35*don,other,second,b[7]+other,base*don/4.,
    ts,ts/h,ts/max(area,1.),ts-t,ion*(ts-t),lp-.011*ts-.35*don,
    max(0.,rot-6.),excess,ion*excess,rot*lp/h,
    diam,mean,diam/h,mean/h,reach,edge,ion*edge,reach*rot/h,
    amph,float(radial.std()),sulf,mask,lp+mask,t-20.*mask
  ]+b+p+elem+spacing
  for strength in (min(1.,acid/2.5),min(1.,base/2.1)):
    x.extend([strength*v for v in (lp-3.,max(0.,lp-4.),(rot-4.)/3.,
              (t-70.)/40.,ar-2.,don-1.,fsp,spacing[7]/5.)])
  x.extend(rd.SlogP_VSA_(m))
  x.extend(rd.SMR_VSA_(m))
  x.extend(rd.PEOE_VSA_(m))
  x.extend(electro)
  q = [lp/3.,adj/2.55,(.67*t+.33*ts-10.*mask)/68.,
       h/21.,(don-.55*mask)/2.7,acc/5.2,ar/3.3,rot/9.,fsp,
       base/2.25,acid/2.35,polar/.55,prior/3.1,diam/22.]
  return x,q,z

def _features(smiles):
  rows,compact = [],[]
  indices,values,ptr = [],[],[0]
  paths,pairs = [],[]
  for s in smiles:
    m = _mol(s)
    x,q,elements = _desc(m)
    rows.append(x)
    compact.append(q)
    info = {}
    fp = rd.GetMorganFingerprint(m,3,bitInfo=info)
    for key,count in fp.GetNonzeroElements().items():
      i,r = info[key][0]
      z = elements[i]
      w = 1.19 if z==7 else 1.09 if z in (8,16) else 1.
      indices.append(key%_W)
      values.append(w*(.24,1.,.79,.48)[r]*count**.85)
    fp = rd.GetTopologicalTorsionFingerprint(m)
    for key,count in fp.GetNonzeroElements().items():
      indices.append(_W+key%_W)
      values.append(.61*count**.72)
    info = {}
    fp = rd.GetMorganFingerprint(m,2,useFeatures=True,bitInfo=info)
    for key,count in fp.GetNonzeroElements().items():
      r = info[key][0][1]
      if r:
        indices.append(2*_W+key%_W)
        values.append((0.,.43,.37)[r]*count**.70)
    pol = [i for i,z in enumerate(elements) if z in (7,8,16)]
    if pol:
      fp = rd.GetAtomPairFingerprint(m,maxLength=5,fromAtoms=pol)
      for key,count in fp.GetNonzeroElements().items():
        indices.append(3*_W+key%_W)
        values.append(.43*count**.74)
    fp = Chem.UnfoldedRDKFingerprintCountBased(
        m,minPath=2,maxPath=4,useHs=False,branchedPaths=False)
    for key,count in fp.GetNonzeroElements().items():
      indices.append(4*_W+key%_W)
      values.append(.28*count**.72)
    ptr.append(len(indices))
    paths.append(Chem.RDKFingerprint(
        m,minPath=1,maxPath=6,fpSize=_BITS,nBitsPerHash=1))
    pairs.append(rd.GetHashedAtomPairFingerprintAsBitVect(
        m,nBits=_BITS,maxLength=12))
  a = sparse.csr_matrix(
      (np.asarray(values,np.float32),np.asarray(indices,np.int32),
       np.asarray(ptr,np.int32)),shape=(len(smiles),5*_W))
  a.sum_duplicates()
  a.sort_indices()
  norm = np.asarray(a.multiply(a).sum(axis=1)).ravel()
  return _clean(rows),_clean(compact),a,norm,paths,pairs

def _kernel(x,q,a,norm,paths,pairs,training,fitting):
  tx,tq,at,tn,tp,ta = training
  k = x@tx.T
  k *= .0035
  d = cdist(q,tq,metric="sqeuclidean")
  d *= -.5
  np.exp(d,out=d)
  k += .31*d
  dot = (a@at).toarray()
  k += .0054*dot
  k += (.0005*dot)*d
  den = norm[:,None]+tn[None,:]
  den -= dot
  np.maximum(den,1.e-6,out=den)
  dot /= den
  del den
  d *= .14
  d += .24
  d *= dot
  k += d
  del d,dot
  bulk = DataStructs.BulkTanimotoSimilarity
  for w,query,ref in ((.195,paths,tp),(.155,pairs,ta)):
    if fitting:
      for i,fp in enumerate(query):
        k[i,:i+1] += w*np.asarray(bulk(fp,ref[:i+1]))
    else:
      for i,fp in enumerate(query):
        k[i] += w*np.asarray(bulk(fp,ref))
  return k

def _latent(y):
  return 2.55*np.sinh((y-1.5)/2.55)

def fit(smiles,y):
  with threadpool_limits(limits=1):
    y = np.asarray(y,dtype=float).ravel()
    x,q,a,norm,paths,pairs = _features(smiles)
    prior = x[:,4]
    forest = ExtraTreesRegressor(
        n_estimators=96,max_features=.40,min_samples_leaf=2,
        bootstrap=False,random_state=16217,n_jobs=1)
    forest.fit(x,y-.60*prior)
    rhs = np.column_stack((y-prior,_latent(y)-_latent(prior),np.ones(len(y))))
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.30)
    scale[-32:] *= 1.55
    x = np.clip((x-center)/scale,-5.,5.)
    training = (x,q,a.T.tocsr(),norm,paths,pairs)
    k = _kernel(x,q,a,norm,paths,pairs,training,True)
    k.flat[::len(y)+1] += .215
    factor = cho_factor(k.T,lower=False,overwrite_a=True,check_finite=False)
    sol = cho_solve(factor,rhs,overwrite_b=True,check_finite=False)
    bias = sol[:,:2].sum(axis=0)/sol[:,2].sum()
    alpha = sol[:,:2]-sol[:,2,None]*bias
    return center,scale,training,alpha,bias,forest

def predict(state,smiles):
  if len(smiles)==0:
    return np.empty(0,dtype=float)
  center,scale,training,alpha,bias,forest = state
  parts = []
  with threadpool_limits(limits=1):
    for start in range(0,len(smiles),512):
      x,q,a,norm,paths,pairs = _features(smiles[start:start+512])
      prior = x[:,4].copy()
      tree = forest.predict(x)+.60*prior
      x = np.clip((x-center)/scale,-5.,5.)
      k = _kernel(x,q,a,norm,paths,pairs,training,False)
      r = k@alpha+bias
      direct = prior+r[:,0]
      curved = 1.5+2.55*np.arcsinh((_latent(prior)+r[:,1])/2.55)
      pred = .55*direct+.35*curved+.10*tree
      parts.append(np.clip(pred,-1.5,4.5))
  return np.nan_to_num(np.concatenate(parts),nan=2.18,posinf=4.5,neginf=-1.5)
