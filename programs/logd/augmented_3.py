import math
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D, rdPartialCharges as PC
from rdkit.Chem.MolStandardize import rdMolStandardize as MS

W=(.318,.108,.144,.133,.0031,.074)
P=tuple("""
[O;H1,-]-[C,S,P](=[O,S])
[nH]1nnnc1
[nH]1nncn1
[N;H1]([C](=O))[S](=O)=O
[N;H1]([C](=O))[C](=O)
[N;H1,H2]-[S](=O)=O
[C;X3](=[N;X2])-[N;X3]
[N+;X4]
[nX2]1~[#6]~[nX3]~[#6]~[#6]1
[nX2]1:c:c:c(-[N;X3]):c:c:1
[O;H1]-c
[O;H1]-[C;X4]
[nH]
[nX2]
[N;X3;H0,H1,H2]-c
[O;X2;H0]([#6])[#6]
[C;X3]=O
[S;X4](=O)(=O)
[N,O;H1,H2]-c:c-[C,S](=[O,N])
[N,O;H1,H2]-c:c-[O,N;H0]
[C;X4]([F])([F])[F]
[C;X2]#[N]
[CH2;R0]-[CH2;R0]-[CH2;R0]
[C;X3](=[O,S])([N;X3])[N;X3]
[N;H1,H2]-C(=[O,S])-[N,O]-c:[nX2]
[N,O;H1,H2]-[C,S](=O)-c:[nX2]
[N,O;H1,H2]-[C,S](=O)-c:c-[O,N;H0]
[N,O;H1,H2]-c:c-c:[nX2]
[N;H1]([a])-[C,S](=O)
[N;H1]([a])[a]
[N;H1,H2]-C(=[O,S])-[N,O]-c:c-[O,N;H0]
[N,O;H1,H2]-c:c-N-C(=O)
""".split())
SP3=Chem.HybridizationType.SP3
SP2=Chem.HybridizationType.SP2

def Z(a): return a.GetAtomicNum()
def nbr(a): return a.GetNeighbors()
def ar(a): return a.GetIsAromatic()
def idx(a): return a.GetIdx()

def _mol(s,u):
  m=Chem.MolFromSmiles(s)
  if m is None or not m.GetNumAtoms(): return Chem.MolFromSmiles("C")
  if "." in s:
    m=max(Chem.GetMolFrags(m,asMols=True),key=lambda x:(
      sum(Z(a)==6 for a in x.GetAtoms()),x.GetNumHeavyAtoms(),
      Chem.MolToSmiles(x)))
  if any(a.GetFormalCharge() for a in m.GetAtoms()):
    try:
      v=u.uncharge(m)
      Chem.SanitizeMol(v)
      m=v
    except (ValueError,RuntimeError):
      pass
  return m

def _strength(p):
  x=math.log10(1.+10.**(p-7.4))
  return min(3.72,.79*x+.27*max(0.,x-2.2))

def _bases(m,mt,d):
  pk={}
  count=0
  for a in m.GetAtoms():
    i=idx(a)
    if a.GetFormalCharge()>0 and not any(
        b.GetFormalCharge()<0 for b in nbr(a)):
      pk[i]=13.
    if Z(a)!=7 or a.GetFormalCharge() or ar(a) or a.GetTotalValence()!=3:
      continue
    ns=list(nbr(a))
    if not ns or len(ns)>3 or any(
        Z(b)!=6 or b.GetHybridization()!=SP3 for b in ns):
      continue
    count+=1
    p0=(0.,10.05,10.38,9.45)[len(ns)]+.35*a.IsInRing()
    p=p0
    for b in ns:
      for c in nbr(b):
        if idx(c)==i: continue
        z=Z(c)
        if ar(c): p-=.94 if z==6 else 1.38
        elif z!=6: p-=2.3
        elif c.GetHybridization()!=SP3:
          p-=1.8 if any(Z(e) in (7,8,16) for e in nbr(c)) else .62
        else:
          for e in nbr(c):
            if idx(e) in (idx(b),i): continue
            v=Z(e)
            if v in (7,8,16,9,17,35):
              p-={7:.56,8:1.08,16:.70}.get(v,1.10)
            elif ar(e): p-=.18
            elif v==6 and e.GetHybridization()!=SP3: p-=.20
    alk=sum(b.GetDegree()-1 for b in ns)
    p+=max(0.,1.-(p0-p)/1.5)*(.42+.105*alk-.24*a.IsInRing())
    pk[i]=p
  for r in mt[6]: pk[r[0]]=11.3
  for r in mt[8]: pk[r[0]]=6.85
  for r in mt[9]:
    donor=m.GetAtomWithIdx(r[4])
    p=9.08+.25*(2-donor.GetTotalNumHs())
    for b in nbr(donor):
      if idx(b)==r[3]: continue
      if ar(b): p-=1.15
      elif Z(b)!=6 or b.GetHybridization()!=SP3: p-=2.4
    for j in (r[1],r[2],r[5],r[6]):
      for b in nbr(m.GetAtomWithIdx(j)):
        if idx(b) in r: continue
        z=Z(b)
        if z in (9,17,35): p-=.92
        elif z in (7,16) and not ar(b): p-=.45
        elif z==6 and b.GetHybridization()==SP3:
          p-=.75 if any(Z(c)==9 for c in nbr(b)) else -.14
    pk[r[0]]=max(pk.get(r[0],0.),p)
  if not pk: return count,0.,0.,0.
  order=sorted(pk,key=lambda j:(-pk[j],j))
  first=order[0]
  extra=second=0.
  for j in order[1:]:
    x=max(1.5,d[first,j]-1.)
    extra+=_strength(pk[j])
    second+=_strength(pk[j]-.25-8.2/x**1.27)
  return count,_strength(pk[first]),min(3.,extra),min(3.,second)

def _aryl(m,mt,d):
  sites=[]
  for i,s,_,_ in mt[5]:
    a=m.GetAtomWithIdx(i)
    direct=[b for b in nbr(a) if ar(b)]
    if direct:
      sites.append((idx(direct[0]),i,8.72,1.))
    elif a.GetTotalNumHs()==2:
      other=[b for b in nbr(m.GetAtomWithIdx(s)) if ar(b)]
      if other: sites.append((idx(other[0]),s,10.10,.73))
  for i,j in mt[10]: sites.append((j,i,9.87,.90))
  if not sites: return 0.,0.,0.
  rings=m.GetRingInfo().AtomRings()
  penalties=[]
  direct_sulf=activated=0
  for anchor,omit,p,scale in sites:
    ring=set()
    for r in rings:
      if anchor in r and len(r)<=6: ring.update(r)
    w=0.
    if p<9.:
      direct_sulf+=1
      w+=.34*m.GetAtomWithIdx(anchor).IsInRingSize(5)
    for a in m.GetAtoms():
      j=idx(a)
      t=d[anchor,j]
      if j==anchor or not ar(a) or t>4: continue
      z=Z(a)
      if j not in ring:
        if z==7 and not a.GetTotalNumHs(): w+=.16
        continue
      if z==7 and not a.GetTotalNumHs():
        w+=1.17 if t==1 else .42 if t==2 else .86
      elif z in (8,16) and t==1: w+=.78
      if z!=6: continue
      for b in nbr(a):
        if idx(b)==omit or ar(b): continue
        bz=Z(b)
        f=1. if t in (1,3) else .68
        if bz in (9,17,35,53): w+=.50*f
        elif bz==7 and b.GetFormalCharge()>0: w+=2.15*f
        elif bz==16 and b.GetTotalValence()>=5: w+=1.24*f
        elif bz==6:
          near=[Z(u) for u in nbr(b)]
          if b.GetHybridization()==Chem.HybridizationType.SP: w+=1.45*f
          elif near.count(9)>=2: w+=1.11*f
          elif 8 in near and b.GetHybridization()==SP2: w+=.92*f
    p-=scale*w
    activated+=int(p<7.8)
    penalties.append(min(2.5,.87*math.log10(1.+10.**(7.4-max(2.,p)))))
  penalties.sort(reverse=True)
  return min(2.85,penalties[0]+.32*sum(penalties[1:])),direct_sulf,activated

def _acid(m,mt,d):
  losses=[]
  span=shield=0.
  for i,j,k in mt[0]:
    a=m.GetAtomWithIdx(j)
    span=max(span,float(np.max(d[j])))
    shield+=np.count_nonzero(d[j]<=3)-4
    if Z(a)!=6:
      losses.append(3.3)
      continue
    p=4.78
    for b in nbr(a):
      if idx(b) in (i,k): continue
      aromatic=ar(b)
      if aromatic: p=4.22
      elif Z(b)!=6: p=3.5
      elif b.GetHybridization()!=SP3: p=4.4
      else: p+=.08*max(0,b.GetDegree()-2)
      for c in nbr(b):
        if idx(c)==j: continue
        z=Z(c)
        if z in (9,17,35): p-=1.34
        elif z in (7,8,16): p-=.78 if ar(c) else 1.10
        elif ar(c) and not aromatic: p-=.40
        elif z==6 and not aromatic and c.GetHybridization()==SP2: p-=.52
        for e in nbr(c):
          if idx(e)!=idx(b) and Z(e) in (7,8,9,16,17):
            p-=.20 if aromatic else .40
    x=7.4-max(1.,p)
    losses.append(x-math.log10(1.+10.**(x-3.55)))
  return max(losses,default=0.),17.*math.tanh(span/17.),shield

def _topo(m,d):
  atoms=list(m.GetAtoms())
  z=np.asarray([Z(a) for a in atoms])
  polar=(z==7)|(z==8)
  h=np.asarray([a.GetTotalNumHs() for a in atoms])
  donor=polar&(h>0)
  accept=(z==8)|((z==7)&(h==0))
  arom=np.asarray([ar(a) for a in atoms])
  fluor=z==9
  hyd=(z==6)|fluor|(z==17)|(z==35)|(z==53)
  near=np.min(d[:,polar],axis=1,initial=9.)
  cn=np.count_nonzero
  far=cn(hyd&(near>=3))
  vf=cn(hyd&(near>=4))
  af=cn(arom&(z==6)&(near>=3))
  pp=np.sum(d[polar][:,polar]<=3,axis=1)
  iso=cn(pp==1)
  cl=cn(pp>=3)
  da=d[donor][:,accept]
  hb=cn(np.any((da>=3)&(da<=5),axis=1))
  short=cn((da>=3)&(da<=4))
  dh=d[:,hyd]
  sh=np.sum(dh[polar]<=2,axis=1)
  ex=cn(sh<=2)
  bu=cn(sh>=6)
  avg=float(np.mean(sh)) if sh.size else 0.
  size=max(1,len(atoms))
  env=np.sum((dh<=2)+.55*(dh==3)+.22*(dh==4),axis=1)
  access=np.exp(-.16*env)
  ed=access[donor].sum()
  ea=access[accept].sum()
  parts=[{i} for i in range(size)]
  links=0
  for b in m.GetBonds():
    if not b.GetIsConjugated(): continue
    links+=not b.GetIsAromatic()
    group=parts[b.GetBeginAtomIdx()]|parts[b.GetEndAtomIdx()]
    for i in group: parts[i]=group
  pi=max(map(len,parts))
  topo=[
    far/20.,vf/14.,af/15.,iso/5.,cl/7.,hb/3.,short/4.,ex/5.,
    bu/5.,np.max(sh,initial=0)/9.,avg/4.5,np.max(d)/15.,
    np.max(near)/6.5,np.mean(d)/math.sqrt(size),
    np.sum(polar)*2.5/size,np.sum(arom)/size,ed/2.,ea/3.5,
    pi/22.,links/9.,pi/size]
  lin=[.025*far,.023*vf,.027*af,.077*iso,.056*cl,
       .108*hb,.064*ex,.063*bu,.075*avg,.24*ed,.15*ea,
       .031*pi,.045*links,.17*pi/size]
  PC.ComputeGasteigerCharges(m)
  q=np.array([[float(a.GetProp("_GasteigerCharge")),
               float(a.GetProp("_GasteigerHCharge"))] for a in atoms])
  q=np.nan_to_num(q,nan=0.,posinf=0.,neginf=0.)
  cf=(z==6)[:,None]&(d[:,fluor]==1)
  transfer=.72*cf*q[fluor,0]
  q[:,0]+=transfer.sum(axis=1)
  q[fluor,0]-=transfer.sum(axis=0)
  nf=cf.sum(axis=1)
  lin.extend([.09*cn((nf==1)&~arom),.08*cn(nf==2),.075*cn((nf==1)&arom)])
  net=q.sum(axis=1)
  hp=q[:,1]/np.maximum(1,h)
  pot=np.sum(net[None,:]/(1.+d),axis=1)
  hd=q[donor,1].sum()
  ab=np.abs(net).sum()
  elec=[
    q[:,0].min()/.38,q[:,0].max()/.43,hp.max()/.32,
    hd/1.2,ab/5.,np.abs(q[:,0]).sum()/7.,ab/size/.16,
    pot.min()/.36,pot.max()/.36,np.sum(net*pot)/1.6,
    np.sum(q[:,0]**2)/1.7]
  lin.extend([.21*hd,.052*ab,.20*hp.max(),.22*pot.min()])
  v=.29*hyd+.05*h*(z==6)-.21*polar-np.abs(net)
  corr=np.bincount(np.minimum(d,9).astype(int).ravel(),
                   (v[:,None]*v).ravel(),minlength=10)
  patch=np.sum(np.exp(-.43*d)*v[None,:],axis=1)
  profile=list(corr[1:9]/7.)+[patch.max()/3.,patch.min()/2.,
                            patch.std()/1.2,np.mean(patch)/2.5]
  lin.extend([.10*patch.max(),.13*patch.min(),.14*patch.std()])
  table=Chem.GetPeriodicTable()
  outer=np.array([table.GetNOuterElecs(Z(a)) for a in atoms])
  row=np.searchsorted((2,10,18,36,54,86),z)+1.
  u=(1.+4.*(outer-h)/row**2)/np.maximum(1,np.sum(d==1,axis=1))
  e=u+np.sum((u[:,None]-u[None,:])/(1.+d)**2,axis=1)
  knots=(-3.,-1.,-.3,.2,.7,1.2,1.7,2.3,3.,4.,5.5,7.,9.,11.,13.,16.)
  col=np.arange(len(knots))
  pos=np.interp(e,knots,col)
  bins=np.maximum(0.,1.-np.abs(pos[:,None]-col))
  bins[fluor]*=.45
  es=list(np.sqrt(bins.sum(axis=0))/2.5)+[
    e.max()/16.,e.min()/5.,e[donor].sum()/23.,
    e[accept].sum()/55.,e[arom].sum()/25.]
  lin.extend([.015*e[donor].sum(),.021*np.minimum(e,0.).sum()])
  return topo,lin,elec,es,profile

def _limited(x):
  return x-.79*np.logaddexp(0.,x-5.15)+.42*np.logaddexp(0.,-x-1.35)

def _desc(m,pats):
  mt=[m.GetSubstructMatches(p) for p in pats]
  hits=[len(set(r[0] for r in rows)) for rows in mt]
  (ao,t1,t2,acyl,imide,sulf,amidine,quat,imid,aminopyr,
   phenol,alcohol,nh,pyr,aniline,ether,carbonyl,sulfone,
   intra1,intra2,cf3,nitrile,chain)=hits[:23]
  mask={}
  for k,w in ((18,.72),(19,.42),(24,.97),(25,.58),(26,.78),
              (27,.82),(30,.56),(31,.46)):
    for r in mt[k]: mask[r[0]]=max(mask.get(r[0],0.),w)
  cover=min(2.5,sum(mask.values()))
  d=Chem.GetDistanceMatrix(m)
  weak,arylsulf,activated=_aryl(m,mt,d)
  carbox,span,shield=_acid(m,mt,d)
  topo,ltopo,elec,es,profile=_topo(m,d)
  amines,base,extra,second=_bases(m,mt,d)
  atoms=Counter(Z(a) for a in m.GetAtoms())
  heavy=m.GetNumHeavyAtoms()
  q=Chem.GetFormalCharge(m)
  acid_n=max(ao+t1+t2+acyl,-q)
  fixed=max(quat,q)
  strong=max(carbox,2.35*min(1,t1+t2+acyl),2.28*min(1,max(0,-q)))
  acid=min(3.65,strong+.76*max(0,acid_n-1)+.28*imide+.07*sulf
           +weak*(.42 if acid_n else 1.))
  lp,mr=D.CalcCrippenDescriptors(m)
  psa=D.CalcTPSA(m)
  mass=D.CalcExactMolWt(m)
  donor=D.CalcNumHBD(m)
  accept=D.CalcNumHBA(m)
  rot=D.CalcNumRotatableBonds(m)
  aromatic=D.CalcNumAromaticRings(m)
  rings=D.CalcNumRings(m)
  nonar=rings-aromatic
  sp3=D.CalcFractionCSP3(m)
  amide=D.CalcNumAmideBonds(m)
  aratoms=sum(ar(a) for a in m.GetAtoms())
  f,cl,br=min(5,atoms[9]),atoms[17],atoms[35]+atoms[53]
  n,o,s=atoms[7],atoms[8],atoms[16]
  isolated=max(0.,base-2.)/(1.+.6*max(0,n+o-1)+.4*aromatic)
  loss=base+acid+.13*extra+.70*second
  soft=_limited(lp)
  adj=.48*_limited(lp-loss)+.52*(soft-loss)+.42*cover-.16*isolated
  mu=2.18+.55*(soft-3.)-.62*acid-.54*(base+.16*extra+.6*second)
  mu=max(-1.2,min(4.15,mu+.37*cover-.23*isolated))
  amp=min(1.,loss/2.)*max(0.,lp-4.)*max(0,rot-6)/9.
  scale=(1.+.16*max(0.,lp-4.9)**2+.003*max(0,heavy-35)**2
         +.009*max(0,rot-9)**2+.21*amp**2)**-.5
  chain=5.*math.tanh(chain/5.)
  lin=[
    1.,.23*(lp-3.),.34*(soft-3.),.30*(adj-2.2),
    .43*base,.42*acid,.19*extra,.23*second,.19*amines,.15*isolated,
    .25*amidine,.25*fixed,.24*acid_n,.15*imid,.14*aminopyr,
    .17*donor,.095*accept,.0055*(psa-75.),.009*(mr-105.),
    .0017*(mass-375.),.048*rot,.12*aromatic,.10*nonar,
    .27*sp3,.13*amide,.085*n,.085*o,.085*s,.065*f,.10*cl,.10*br,
    .15*phenol,.15*alcohol,.13*nh,.11*pyr,.11*aniline,.10*ether,
    .10*carbonyl,.13*sulfone,.14*sulf,.17*intra1,.15*intra2,
    .12*cf3,.12*nitrile,.12*imide,.15*arylsulf,.17*activated,.19*weak,
    .043*(soft-3.)*base,.042*(soft-3.)*acid,.12*carbox,
    .022*span,.043*shield,.074*chain,.032*min(4,chain)*acid]+ltopo
  lin.extend(v*w for v,w in zip(hits[23:],(.18,.20,.16,.16,.16,.11,.12,.15,.13)))
  lin.append(.15*cover)
  for occ in (min(1.,acid/2.4),min(1.,base/2.1)):
    lin.extend(occ*v for v in (.095*(donor-1),.045*(n-3),
               .003*(psa-85.),.003*(mr-105.),.065*amide,.055*pyr))
  lin.append(.065*acid*base)
  phys=[(.22*lp+.78*soft)/2.55,adj/2.30,base/2.05,acid/2.22,
        extra/4.,second/3.8,(donor-.65*cover)/2.75,(psa-12*cover)/82.,mr/105.]
  bulk=[
    mass/420.,heavy/31.,(heavy-atoms[6]-.75*atoms[9])/12.,
    accept/7.,donor/4.,rot/11.,aromatic/4.4,nonar/4.5,
    rings/5.3,n/7.2,o/6.5,s/2.8,f/6.,cl/3.3,br/2.,
    psa/126.,sp3/.79,aratoms/20.,amide/4.2,
    pyr/4.6,alcohol/2.8,phenol/2.4,lp/5.,base/3.7,acid/3.8,
    psa/max(1.,mass)*2.2,lp/math.sqrt(max(1,heavy))/1.7,
    chain/6.,span/28.,shield/10.,cover/3.5]
  surf=list(D.SlogP_VSA_(m))+list(D.SMR_VSA_(m))+list(D.PEOE_VSA_(m))
  return lin,phys,bulk,np.sqrt(np.maximum(0.,surf))/11.,topo,elec,es,profile,mu,scale

def _counts(m,k):
  if k==0: fp=D.GetMorganFingerprint(m,2)
  elif k==1: fp=D.GetMorganFingerprint(m,2,useFeatures=True)
  elif k==2: fp=D.GetAtomPairFingerprint(m,maxLength=12)
  elif k==3:
    fp=Chem.UnfoldedRDKFingerprintCountBased(
      m,minPath=2,maxPath=5,useHs=False,branchedPaths=True)
  elif k==4:
    counts=D.GetMorganFingerprint(m,1).GetNonzeroElements()
    out={~key:.8*c for key,c in counts.items()}
    for key,c in counts.items():
      for j in range(min(c,12)):
        out[(key<<4)+j]=1.
    return out
  else: fp=D.GetTopologicalTorsionFingerprint(m)
  return fp.GetNonzeroElements()

def _fp(mols,k,vocab):
  fitting=vocab is None
  if fitting: vocab={}
  col,val,ptr=[],[],[0]
  norm=np.empty(len(mols))
  for i,m in enumerate(mols):
    total=0.
    for key,count in _counts(m,k).items():
      v=count if k==4 else math.sqrt(count)
      total+=v*v if k==4 else count
      j=vocab.get(key)
      if j is None:
        if not fitting: continue
        j=len(vocab)
        vocab[key]=j
      col.append(j)
      val.append(v)
    ptr.append(len(col))
    norm[i]=total
  x=csr_matrix((np.asarray(val,float),np.asarray(col,np.int32),
                np.asarray(ptr,np.int32)),shape=(len(mols),len(vocab)))
  x.sort_indices()
  return vocab,x,norm

def _features(smiles,saved=None):
  u=MS.Uncharger()
  pats=[Chem.MolFromSmarts(p) for p in P]
  mols=[_mol(s,u) for s in smiles]
  rows=[_desc(m,pats) for m in mols]
  dense=tuple(np.nan_to_num(np.asarray(v,float),nan=0.,posinf=0.,neginf=0.)
              for v in zip(*rows))
  fps=tuple(_fp(mols,k,None if saved is None else saved[1][k][0])
            for k in range(len(W)))
  return (dense[:-2],fps),dense[-2],dense[-1]

def _kernel(left,right):
  a,af=left
  b,bf=right
  out=np.einsum("ik,jk->ij",a[0],b[0],optimize=False)
  for i,w in enumerate((0.,.48,.225,.12,.075,.07,.075,.067)):
    if not i: continue
    d=cdist(a[i],b[i],metric="sqeuclidean")
    d*=-.5
    np.exp(d,out=d)
    d*=w
    out+=d
    del d
  for k,w in enumerate(W):
    _,x,xx=af[k]
    _,z,zz=bf[k]
    cross=(x@z.T).toarray()
    if k!=4:
      if k==3: out+=.00037*cross
      den=xx[:,None]+zz[None,:]
      den-=cross
      np.maximum(den,1.e-12,out=den)
      cross/=den
      del den
    cross*=w
    out+=cross
    del cross
  return out

def fit(smiles,y):
  features,mu,scale=_features(smiles)
  gram=_kernel(features,features)
  gram.flat[::len(smiles)+1]+=.115/(scale*scale)
  alpha=solve(gram.T,(np.asarray(y,float)-mu)/scale,
              assume_a="pos",overwrite_a=True,check_finite=False)
  return alpha,features

def predict(state,smiles):
  alpha,train=state
  answer=np.empty(len(smiles))
  for start in range(0,len(smiles),384):
    stop=min(start+384,len(smiles))
    query,mu,scale=_features(smiles[start:stop],train)
    gram=_kernel(query,train)
    answer[start:stop]=mu+scale*np.einsum(
      "ij,j->i",gram,alpha,optimize=False)
    del query,gram
  return np.clip(answer,-1.5,4.5)
