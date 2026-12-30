import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import cdist

Z=(3,4,5,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,
   37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,55,56,57,72,73,
   74,75,76,77,78,79,80,81,82,83)
N=52
T=7

def _sites(x):
  z=x[:,2:5]
  t=3-(z==7).sum(1)+2*(z==9).sum(1)+3*(z==16).sum(1)
  return np.searchsorted(Z,x[:,0]),np.searchsorted(Z,x[:,1]),t

def _effects(y,w):
  total=np.maximum(w.sum((1,2)),1.)
  mu=y.sum((1,2))/total
  na=np.maximum(w.sum(2),1.)
  nb=np.maximum(w.sum(1),1.)
  r=y-mu[:,None,None]*w
  a=np.zeros((T,N))
  b=np.zeros((T,N))
  for k in range(10):
    da=r.sum(2)/na
    a+=da
    r-=da[:,:,None]*w
    db=r.sum(1)/nb
    b+=db
    r-=db[:,None,:]*w
  s=np.sqrt((r*r).sum((1,2))/total+1.e-10)
  return mu,a,b,s,r/s[:,None,None]

def _pos(m):
  d,u=np.linalg.eigh(.5*(m+m.T))
  return (u*np.maximum(d,.025))@u.T

def _cov(r,w):
  f=r.reshape(T,-1)
  h=w.reshape(T,-1)
  c=(f@f.T)/np.maximum(h@h.T,1.)
  off=1.-np.eye(N)
  x=(r*off).reshape(T,-1)
  y=(w*off).reshape(T,-1)
  u=r.transpose(0,2,1).reshape(T,-1)
  v=w.transpose(0,2,1).reshape(T,-1)
  rev=(x@u.T)/np.maximum(y@v.T,1.)
  plus=_pos(c+rev)
  minus=_pos(c-rev)
  direct=.5*(plus+minus)
  reverse=.5*(plus-minus)
  s=np.sqrt(np.diag(direct))
  norm=s[:,None]*s[None,:]
  return direct/norm,reverse/norm

def _complete(r,w,c):
  z=r.reshape(T,-1).T
  mask=w.reshape(T,-1).T
  m=c[None]*mask[:,:,None]*mask[:,None,:]
  m+=np.eye(T)[None]*(1.08-mask[:,:,None])
  coeff=np.linalg.solve(m,z[:,:,None])[:,:,0]
  return (z+(1.-mask)*(coeff@c.T)).T.reshape(r.shape)

def _rq(x):
  return 1./(1.+.5*cdist(x,x,'sqeuclidean'))

def _periodic():
  z=np.asarray(Z)
  p=np.searchsorted((2,10,18,36,54,86),z)+1
  g=z-np.asarray((0,2,10,18,36,54))[p-1]
  g=g+10*((p<=3)&(g>2))
  g=g-14*((p==6)&(g>3))
  v=np.asarray((0.,1.,2.,3.,4.,5.,5.2,4.3,3.3,2.8,2.3,1.6,
                2.,3.,3.8,4.,4.))[g]
  gp=np.column_stack((g/1.65,p/2.4))
  vp=np.column_stack((v/1.22,p/2.7))
  return .62*_rq(gp)+.38*_rq(vp)

def _profile(r):
  v=r.transpose(1,0,2).reshape(N,-1)
  v=v-v.mean(1,keepdims=True)
  c=(v@v.T)/v.shape[1]
  rms=np.sqrt(np.maximum(np.diag(c),.0001))
  corr=c/(rms[:,None]*rms[None,:])
  amp=np.clip(rms/np.sqrt(np.mean(rms*rms)),.52,1.85)
  return corr,amp

def _std(u,floor):
  v=u.T
  return (v-v.mean(0))/np.maximum(v.std(0),floor)/np.sqrt(T)

def _site(y,l,ry,rl,periodic):
  sy=_std(y,.055)
  sl=_std(l,.018)
  contrasts=_std(y-y.mean(0,keepdims=True),.035)
  zy=np.column_stack((.72*sy,.72*contrasts,.65*sl))
  ey,amp=_profile(ry)
  el,unused=_profile(rl)
  k=(.115*np.eye(N)+.205*periodic+.19*_rq(zy)
     +.095*_rq(1.14*sl)+.305*ey+.09*el)
  scale=amp**.38
  return k*scale[:,None]*scale[None,:]

def _geometry(x,indices,lattice):
  a,b,t=indices
  mu,laa,lb,scale=lattice
  length=x[:,5]
  err=length-mu[t]-laa[t,a]-lb[t,b]
  residual=np.arcsinh(err/np.maximum(scale[t],.052))
  q=x[:,6:].reshape(-1,5,3)
  delta=np.abs(q[:,:2,None,:]-q[:,None,2:,:])
  d=np.sort(np.minimum(delta,1.-delta),axis=-1)
  da=d[:,0]
  db=d[:,1]
  va=da-np.asarray((0.,.5,.5))
  vb=db-np.asarray((0.,0.,.5))
  ua=np.sqrt((va*va).sum(-1))
  ub=np.sqrt((vb*vb).sum(-1))
  ra=np.sqrt((da*da).sum(-1))-np.sqrt(.5)
  rb=np.sqrt((db*db).sum(-1))-.5
  ab=np.abs(q[:,0]-q[:,1])
  ab=np.sort(.5-np.minimum(ab,1.-ab),axis=1)
  mag=length*np.sqrt(((ua*ua+ub*ub).sum(1)+(ab*ab).sum(1))/7.)
  order=np.argsort(x[:,2:5]+.2*ub+.025*ua,axis=1)
  rows=np.arange(len(x))[:,None]
  v=np.column_stack((ra[rows,order],rb[rows,order],
                     .75*ua[rows,order],.75*ub[rows,order],
                     .60*va[:,:,0][rows,order],
                     .60*vb[:,:,2][rows,order],ab))
  shape=np.arcsinh(v*length[:,None]/.20)/2.9
  g=np.column_stack((residual,np.arcsinh(mag/.18),(length-4.12)/.32))
  return g,shape

def _records(x,lattice):
  a,b,t=_sites(x)
  g,shape=_geometry(x,(a,b,t),lattice)
  ids=tuple(np.flatnonzero(t==i) for i in range(T))
  indices=tuple(j[np.argsort(a[j]*N+b[j],kind='stable')] for j in ids)
  return tuple((a[j],b[j],g[j],shape[j]) for j in indices),indices

def _center(x,z):
  k=cdist(x,z,'sqeuclidean')
  k*=.5
  k+=1.
  np.reciprocal(k,out=k)
  k-=(1./(1.+.5*(x*x).sum(1)))[:,None]
  k-=(1./(1.+.5*(z*z).sum(1)))[None,:]
  k+=1.
  return k

def _geo(left,right,scales):
  g,shape=left[2:]
  h,other=right[2:]
  geom=.085*_center(g[:,(0,2)],h[:,(0,2)])
  geom+=.105*_center(shape,other)
  geom+=.025*(shape@other.T)
  geom*=scales[2]
  geom+=(.10*scales[0])*g[:,0,None]*h[None,:,0]
  geom+=(.075*scales[1])*g[:,1,None]*h[None,:,1]
  return geom

def _gram(left,right,kernels,reverse,geo):
  a,b=left[:2]
  u,v=right[:2]
  ka,kb,cross=kernels
  aa=ka[a[:,None],u]
  bb=kb[b[:,None],v]
  p=aa*bb
  k=p.copy()
  k+=reverse*cross[a[:,None],v]*cross.T[b[:,None],u]
  k+=7.*(a[:,None]==u)
  k+=7.*(b[:,None]==v)
  k+=1.5
  p*=.20
  p+=.55*aa
  p+=.55*bb
  p+=.80
  p*=geo
  k+=p
  return k

def _factors(records,kernels,reverse,geo,noise,single):
  dtype=np.float32 if single else np.float64
  ka,kb,cross=(np.asarray(v,dtype=dtype) for v in kernels)
  swapped=cross[:,None,None,:]*cross.T[None,:,:,None]
  p=ka[:,None,:,None]*kb[None,:,None,:]
  base=p.copy()
  eye=7.*np.eye(N,dtype=dtype)
  base+=eye[:,None,:,None]
  base+=eye[None,:,None,:]
  base+=1.5
  p*=.20
  p+=.55*ka[:,None,:,None]
  p+=.55*kb[None,:,None,:]
  p+=.80
  size=N*N
  base=base.reshape(size,size)
  swapped=swapped.reshape(size,size)
  p=p.reshape(size,size)
  result=[]
  for i in range(T):
    a,b=records[i][:2]
    j=a*N+b
    k=base[j[:,None],j]
    k+=reverse[i]*swapped[j[:,None],j]
    z=p[j[:,None],j]
    z*=geo[i]
    k+=z
    del z
    k[np.diag_indices_from(k)]+=noise[i]
    result.append(la.cho_factor(k.T,lower=True,overwrite_a=True,
                                check_finite=False))
    del k
  return result

def _spectrum(ka,kb):
  fa=np.linalg.cholesky(ka)
  fb=np.linalg.cholesky(kb)
  left,singular,right=np.linalg.svd(fb.T@fa,full_matrices=False)
  fb=fb@(left@right)
  d,u=np.linalg.eigh(.5*(fa.T@fa+fb.T@fb))
  fa=fa@u
  fb=fb@u
  ii=[]
  jj=[]
  signs=[]
  bounds=[0]
  masks=[]
  for parity in (1,-1):
    i,j=np.triu_indices(N,0 if parity==1 else 1)
    order=np.argsort(-(d[i]*d[j]),kind='stable')
    n=len(order)
    cuts=(0,n//5,n//2,n)
    for start,stop in zip(cuts[:-1],cuts[1:]):
      row=i[order[start:stop]]
      col=j[order[start:stop]]
      ii.append(row)
      jj.append(col)
      signs.append(np.full(len(row),parity,dtype=np.float32))
      bounds.append(bounds[-1]+len(row))
      mask=np.zeros((N,N))
      mask[row,col]=1.
      mask[col,row]=1.
      masks.append(mask)
  i=np.concatenate(ii)
  j=np.concatenate(jj)
  sign=np.concatenate(signs)
  scale=np.where(i==j,.5,np.sqrt(.5)).astype(np.float32)
  return (fa,fb),i,j,sign,scale,tuple(bounds),tuple(masks)

def _transform(v,record,spectrum):
  factors,i,j,sign,scale,bounds,masks=spectrum
  a,b=record[:2]
  n=v.shape[1]
  grid=np.zeros((N,N,n),dtype=np.float32)
  grid[a,b]=v
  za=np.ascontiguousarray(factors[0].T,dtype=np.float32)
  zb=np.ascontiguousarray(factors[1].T,dtype=np.float32)
  tmp=(za@grid.reshape(N,-1)).reshape(N,N,n)
  del grid
  v=(zb@tmp.transpose(1,0,2).reshape(N,-1)).reshape(N,N,n)
  del tmp
  result=v[j,i]
  result+=sign[:,None]*v[i,j]
  result*=scale[:,None]
  return result

def _entities(q,alpha,rec,ka,kb,stats):
  a,b=rec[:2]
  m=np.zeros((N,N))
  np.add.at(m,(a,b),alpha)
  j=a*N+b
  full=np.zeros((N*N,N*N),dtype=q.dtype)
  full[j[:,None],j]=q
  full=full.reshape(N,N,N,N)
  pa=np.einsum('abcd,bd->ac',full,kb)
  pb=np.einsum('abcd,ac->bd',full,ka)
  del full
  sa=m@kb@m.T
  sb=m.T@ka@m
  for j,k,p,s in ((0,ka,pa,sa),(2,kb,pb,sb)):
    scale=np.sum(k*p)/max(np.sum(k*s),1.e-8)
    stats[j]+=scale*s
    stats[j+1]+=p

def _calibrate(k,observed,expected):
  f=np.linalg.cholesky(k)
  s=f.T@observed@f
  p=f.T@expected@f
  ridge=max(.30*np.trace(p)/N,1.e-6)
  d,u=np.linalg.eigh(.5*(p+p.T))
  w=(u/np.sqrt(np.maximum(d,0.)+ridge))@u.T
  c=w@(s+ridge*np.eye(N))@w
  d,u=np.linalg.eigh(.5*(c+c.T))
  multiplier=.24+.76*np.clip(d,.18,4.8)**.68
  v=f@u
  result=(v*multiplier)@v.T
  scale=(np.diag(k)/np.diag(result))**.15
  result*=scale[:,None]*scale[None,:]
  old=np.trace(k)-k.sum()/N
  new=np.trace(result)-result.sum()/N
  return .5*(result+result.T)*(old/max(new,1.e-8))

def _inverse(factor):
  if factor[0].dtype==np.float32:
    q,info=la.lapack.spotri(factor[0],lower=1,overwrite_c=1)
  else:
    q,info=la.lapack.dpotri(factor[0],lower=1,overwrite_c=1)
  q=np.tril(q)
  q+=np.tril(q,-1).T
  return q

def _tails(record,alpha,variance,cutoff):
  u=np.abs(alpha)*np.sqrt(np.maximum(variance,.005))
  u/=max(1.4826*np.median(u),1.e-5)
  v=np.minimum(u*u,5.)
  v/=max(v.mean(),1.e-5)
  for idx in record[:2]:
    count=np.bincount(idx,minlength=N)
    ss=np.bincount(idx,weights=v,minlength=N)
    u/=((ss[idx]+32.)/(count[idx]+32.))**.45
  u/=max(1.4826*np.median(u),1.e-5)
  j=np.flatnonzero(u>cutoff)
  prior=np.clip((np.mean(u>2.7)-.0069)/.30,.025,.12)
  odds=prior/(1.-prior)/np.sqrt(8.)
  odds=odds*np.exp(.4375*np.minimum(u[j]**2,36.))
  return j,odds

def _site_update(records,factors,targets,ka,kb,inflation,alpha,noise):
  stats=np.zeros((4,N,N))
  for t in range(T):
    q=_inverse(factors[t])
    factors[t]=None
    if alpha is not None:
      var=1./np.maximum(np.diag(q),1.e-6)
      j,odds=_tails(records[t],alpha[t],var,2.38)
      extra=.31*odds*var[j]/(1.+.20*odds)
      noise[t][j]+=extra
    elif inflation is not None:
      j=np.flatnonzero(inflation[t]>1.e-8)
      extra=inflation[t][j]
    else:
      j=()
    if len(j):
      z=q[:,j]
      h=z[j].copy()
      h[np.diag_indices_from(h)]+=1./extra
      f=la.cho_factor(h,lower=True,check_finite=False)
      q-=z@la.cho_solve(f,z.T,check_finite=False)
    _entities(q,q@targets[t],records[t],ka,kb,stats)
    del q
  return (_calibrate(ka,stats[0],stats[1]),
          _calibrate(kb,stats[2],stats[3]))

def _variance(q,y,alpha,first,h,score,p,noise,v,bv):
  n=len(y)
  s=np.zeros(6)
  tr=np.zeros(6)
  d=np.zeros((6,6))
  s[0]=p@(score*score)
  tr[0]=p@np.diag(h)
  s[1]=noise@(alpha*alpha)
  tr[1]=noise@np.diag(q)
  d[0,0]=p@((h*h)@p)
  d[0,1]=d[1,0]=p@((first*first)@noise)
  d[1,1]=noise@((q*q)@noise)
  qv=q@v
  vv=v.T@qv
  va=v.T@alpha
  width=2*N+1
  for j in range(3):
    block=slice(j*width,(j+1)*width)
    r=j+2
    s[r]=va[block]@va[block]
    tr[r]=np.trace(vv[block,block])
    d[0,r]=d[r,0]=p@np.sum(bv[:,block]**2,axis=1)
    d[1,r]=d[r,1]=noise@np.sum(qv[:,block]**2,axis=1)
    for k in range(3):
      other=slice(k*width,(k+1)*width)
      d[r,k+2]=np.sum(vv[block,other]**2)
  s[-1]=alpha@y-s.sum()
  tr[-1]=n-tr.sum()
  d[:5,5]=tr[:5]-d[:5,:5].sum(axis=1)
  d[5,:5]=d[:5,5]
  d[5,5]=tr[5]-d[5,:5].sum()
  baseline=max((alpha@y-s[2])/max(n-tr[2],1.),.03)
  reg=np.diag(.32*np.maximum(tr,1.)+.01)
  beta=1.+np.linalg.solve(.5*(d+d.T)+reg,s/baseline-tr)
  beta=np.clip(beta,.25,2.8)
  return np.log(beta[[1,3,4,5]]/beta[0])

def _moments(records,factors,targets,kernels,spectrum,c,rev,noise):
  ka,kb,cross=kernels
  laa=np.linalg.cholesky(ka)
  lbb=np.linalg.cholesky(kb)
  size=N*N
  transformed=np.empty((T,size,size),dtype=np.float32)
  scores=np.empty((T,size))
  geometry=np.empty((T,size,2*(2*N+1)),dtype=np.float32)
  stats=np.zeros((4,N,N))
  gains=np.empty((T,4))
  variances=[]
  eye=np.sqrt(7.)*np.eye(N)
  for t in range(T):
    rec=records[t]
    a,b,g,shape=rec
    q=_inverse(factors[t])
    factors[t]=None
    variances.append(1./np.maximum(np.diag(q),1.e-6))
    alpha=q@targets[t]
    _entities(q,alpha,rec,ka,kb,stats)
    scores[t]=_transform(alpha[:,None],rec,spectrum)[:,0]
    first=_transform(q,rec,spectrum)
    transformed[t]=_transform(first.T,rec,spectrum)
    v=np.column_stack((np.full(len(a),np.sqrt(.8)),
                       np.sqrt(.55)*laa[a],np.sqrt(.55)*lbb[b]))
    features=np.column_stack((
        np.full(len(a),np.sqrt(1.5)),eye[a],eye[b],
        np.sqrt(.10)*g[:,0,None]*v,
        np.sqrt(.075)*g[:,1,None]*v)).astype(np.float32)
    bv=first@features
    geometry[t]=bv[:,2*N+1:]
    p=1.+rev[t,t]*spectrum[3]
    gains[t]=_variance(q,targets[t],alpha,first,transformed[t],
                       scores[t],p,noise[t],features,bv)
    del first,q
  bounds=spectrum[5]
  groups=tuple(slice(bounds[i],bounds[i+1]) for i in range(6))
  moment=np.empty((T,T,6))
  mixing=np.empty((T,T,6,6))
  geo_corr=.55*c+.25
  for j,block in enumerate(groups):
    z=scores[:,block]
    s=z@z.T
    tr=np.trace(transformed[:,block,block],axis1=1,axis2=2)
    norm=np.sqrt(np.maximum(tr,.001)/np.maximum(np.diag(s),.001))
    v=geometry[:,block,:].reshape(T,-1).astype(np.float64)
    moment[:,:,j]=s*norm[:,None]*norm[None,:]-geo_corr*(v@v.T)
    del v
    for k in range(j+1):
      vv=transformed[:,block,groups[k]].reshape(T,-1)
      v=vv.astype(np.float64)
      h=v@v.T
      mixing[:,:,j,k]=h
      mixing[:,:,k,j]=h
      del vv,v
  del transformed,geometry
  prior=np.stack((c+rev,c+rev,c+rev,c-rev,c-rev,c-rev))
  delta=np.zeros_like(prior)
  for t in range(T):
    for u in range(t):
      m=mixing[t,u]
      rhs=moment[t,u]-m@prior[:,t,u]
      reg=np.diag(.22*np.maximum(np.diag(m),.1)+.015)
      shift=np.clip(np.linalg.solve(m+reg,rhs),-.48,.48)
      delta[:,t,u]=shift
      delta[:,u,t]=shift
  result=np.empty_like(prior)
  for j in range(6):
    p=prior[j]
    updated=_pos(p+.96*delta[j])
    s=np.sqrt(np.maximum(np.diag(p),1.e-8)/np.diag(updated))
    result[j]=.24*p+.76*updated*s[:,None]*s[None,:]
  gains=np.exp(.42*gains+.40*gains.mean(axis=0))
  gains=np.clip(gains,.38,2.4)
  return (result,_calibrate(ka,stats[0],stats[1]),
          _calibrate(kb,stats[2],stats[3]),gains,variances)

def _robust(record,factor,alpha,variance):
  j,odds=_tails(record,alpha,variance,2.06)
  if not len(j):
    return None
  e=np.zeros((len(alpha),len(j)),order='F')
  e[j,np.arange(len(j))]=1.
  qj=la.cho_solve(factor,e,overwrite_b=True,check_finite=False)
  h=qj[j].copy()
  extra=.68*odds/((1.+.16*odds)*np.diag(h))
  h[np.diag_indices_from(h)]+=1./extra
  return j,qj,la.cho_factor(h,lower=True,check_finite=False)

def _weights(parity,c,scales):
  coeff=np.empty((8,T,T))
  coeff[:6]=parity
  for j in range(2):
    v=np.sqrt(scales[:,j])
    coeff[6+j]=(.55*c+.25)*v[:,None]*v[None,:]
  j=np.arange(T)
  coeff[:,j,j]=0.
  return coeff

def _project(record,alpha,kernels,spectrum):
  a,b,g,shape=record
  ka,kb,cross=kernels
  fa,fb=spectrum[0]
  masks=spectrum[6]
  m=np.zeros((N,N))
  np.add.at(m,(a,b),alpha)
  z=fa.T@m@fb
  plus=.5*(z+z.T)
  minus=.5*(z-z.T)
  out=np.empty((8,N,N))
  for k in range(3):
    out[k]=fa@(plus*masks[k])@fb.T
    out[k+3]=fa@(minus*masks[k+3])@fb.T
  for j,weight in ((0,.10),(1,.075)):
    m.fill(0.)
    np.add.at(m,(a,b),alpha*g[:,j])
    z=.20*(ka@m@kb)
    z+=.55*(ka@m.sum(1))[:,None]
    z+=.55*(m.sum(0)@kb)[None,:]
    z+=.80*m.sum()
    out[6+j]=weight*z
  return out

def _other(record,t,projected,weights):
  a,b,g,shape=record
  z=np.einsum('ij,ijab->iab',weights[:,t,:],projected)
  base=z[:6].sum(0)
  return base[a,b]+g[:,0]*z[6,a,b]+g[:,1]*z[7,a,b]

def fit(X,y):
  a,b,t=_sites(X)
  w=np.zeros((T,N,N))
  yy=np.zeros_like(w)
  ll=np.zeros_like(w)
  np.add.at(w,(t,a,b),1.)
  np.add.at(yy,(t,a,b),y)
  np.add.at(ll,(t,a,b),X[:,5])
  my,ya,yb,sy,ry=_effects(yy,w)
  ml,laa,lb,sl,rl=_effects(ll,w)
  c,rev=_cov(ry,w)
  rev*=.74
  cl,unused=_cov(rl,w)
  fy=_complete(ry,w,c)
  fl=_complete(rl,w,cl)
  periodic=_periodic()
  ka=_site(ya,laa,fy,fl,periodic)
  kb=_site(yb,lb,fy.transpose(0,2,1),fl.transpose(0,2,1),periodic)
  lattice=(ml,laa,lb,sl)
  records,indices=_records(X,lattice)
  targets=tuple((y[j]-my[i])/sy[i] for i,j in enumerate(indices))
  scales=np.ones((T,3))
  geo=[_geo(r,r,s) for r,s in zip(records,scales)]
  parity=np.stack((c+rev,c+rev,c+rev,c-rev,c-rev,c-rev))
  projected=np.zeros((8,T,N,N))
  alpha=[np.zeros(len(j)) for j in indices]
  noise=[.032+.006*np.minimum(r[2][:,1]**2,5.) for r in records]
  reverse=np.diag(rev).copy()
  for stage in range(5):
    if stage==1:
      inflation=[]
      for i in range(T):
        u=np.abs(alpha[i])
        scale=max(1.4826*np.median(u),.45)
        extra=.044*np.clip(u/scale-2.65,0.,10.)
        inflation.append(extra)
        noise[i]+=extra
    if 1<=stage<4:
      ka,kb=_site_update(records,factors,targets,ka,kb,
                         inflation if stage==1 else None,
                         alpha if stage==3 else None,noise)
    if stage==4:
      parity,ka,kb,gains,var=_moments(
          records,factors,targets,kernels,spectrum,c,rev,noise)
      scales=gains[:,1:].copy()
      for i in range(T):
        var[i]=var[i]+(gains[i,0]-1.)*noise[i]
        noise[i]*=gains[i,0]
        r,d,s=scales[i]
        g=records[i][2]
        geo[i]*=s
        geo[i]+=(.10*(r-s))*np.outer(g[:,0],g[:,0])
        geo[i]+=(.075*(d-s))*np.outer(g[:,1],g[:,1])
    spectrum=_spectrum(ka,kb)
    fa,fb=spectrum[0]
    kernels=(ka,kb,fa@fb.T)
    factors=_factors(records,kernels,reverse,geo,noise,0<stage<4)
    if stage in (1,3):
      continue
    if stage==4:
      del geo
    if stage:
      for i in range(T):
        projected[:,i]=_project(records[i],alpha[i],kernels,spectrum)
    weights=_weights(parity,c,scales)
    robust=[None]*T
    for sweep in range((15,0,12,0,35)[stage]):
      if sweep==21:
        robust=[_robust(records[i],factors[i],alpha[i],var[i])
                for i in range(T)]
      sequence=range(T) if sweep%2==0 else range(T-1,-1,-1)
      for i in sequence:
        rhs=targets[i]-_other(records[i],i,projected,weights)
        if stage==2:
          rhs=rhs.astype(np.float32)
        z=la.cho_solve(factors[i],rhs,check_finite=False)
        if robust[i] is not None:
          j,qj,h=robust[i]
          z-=qj@la.cho_solve(h,z[j],check_finite=False)
        alpha[i]=z
        projected[:,i]=_project(records[i],z,kernels,spectrum)
  ij=np.triu_indices(T,1)
  compact=weights[:,ij[0],ij[1]].copy()
  params=(my,sy,lattice,ka,kb,reverse,compact,scales,tuple(alpha))
  return params,records,int(len(y))

def predict(state,X):
  params,train,retained_rows=state
  my,sy,lattice,ka,kb,reverse,compact,scales,alpha=params
  spectrum=_spectrum(ka,kb)
  fa,fb=spectrum[0]
  kernels=(ka,kb,fa@fb.T)
  records,indices=_records(X,lattice)
  projected=np.empty((8,T,N,N))
  for i in range(T):
    projected[:,i]=_project(train[i],alpha[i],kernels,spectrum)
  ij=np.triu_indices(T,1)
  weights=np.zeros((8,T,T))
  weights[:,ij[0],ij[1]]=compact
  weights[:,ij[1],ij[0]]=compact
  result=np.empty(len(X))
  for i in range(T):
    j=indices[i]
    if not len(j):
      continue
    rec=records[i]
    z=_other(rec,i,projected,weights)
    for start in range(0,len(j),384):
      end=min(start+384,len(j))
      left=tuple(v[start:end] for v in rec)
      geo=_geo(left,train[i],scales[i])
      k=_gram(left,train[i],kernels,reverse[i],geo)
      z[start:end]+=k@alpha[i]
    result[j]=my[i]+sy[i]*z
  return result
