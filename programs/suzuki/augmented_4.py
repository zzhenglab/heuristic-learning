def _menus(X):
  q,r=X[:,0],X[:,1]
  p=np.where(q<3,q,3*(q-2)+r-(r>2))
  u,ix=np.unique((p*12+X[:,2])*4+X[:,4],return_inverse=True)
  return np.column_stack((u//48,(u//4)%12,u%4)),ix

def _norm(C):
  C=(C+C.T)*.5
  C=C-C.mean(axis=0)
  C=C-C.mean(axis=1)[:,None]
  return C*(len(C)/max(1.e-12,np.trace(C)))

def _same(a):
  a=np.array(a)
  return (a[:,None]==a[None,:])*1.

def _priors(T):
  q=[0,1,2]+[i for i in range(3,7) for j in range(3)]
  r=[2]*3+[0,1,3]*4
  b=[0,1,2]+[1,2,0]*4
  P=(.19*np.eye(15)+.41*_same(q)+.23*_same(r)
     +.09*_same(b)+.08*_same([i==0 for i in b]))
  a=np.array([.83]*3+[1.]*12)
  P=T@(P*a[:,None]*a[None,:])@T
  L=(.64*np.eye(12)
     +.19*_same([0,0,1,2,3,3,0,4,4,5,5,5])
     +.10*_same([0,0,1,2,3,3,0,2,2,3,3,0])
     +.07*_same([0,1,2,1,3,3,1,0,0,4,4,4]))
  return [_norm(P),_norm(L),_norm(.88*np.eye(4)+.12*_same([0,0,1,2]))]

def _init(C,prior,O):
  H,v,n=prior
  P=[O@H[j]@O.T+v[j]*C[0] for j in range(4)]
  return (P,C[1],C[2],np.ones(15)*n)

def _features(x,z,par):
  P,L,S,n=par
  p=[A[x[:,0,None],z[None,:,0]] for A in P]
  return p,L[x[:,1,None],z[None,:,1]],S[x[:,2,None],z[None,:,2]]

def _kernel(F):
  p,l,s=F
  return p[0]+p[1]*l+s*(p[2]+p[3]*l)

def _inverse(K):
  return la.cho_solve(la.cho_factor(K),np.eye(len(K)))

def _coeff(A,B,Y):
  m=Y.mean(axis=1)
  d=(Y-m[:,None,:]).reshape(len(Y),16)
  return A@m,(B@d).reshape(len(Y),8,2)

def _missing(A,B,Y,i,j):
  n=len(Y)
  H=(j[:,None]==j[None,:])*1.-.125
  R=_inverse(A[i[:,None],i]/64.+H*B[i[:,None],i])
  a,d=_coeff(A,B,Y)
  Y[i,j]-=R@(a[i]/8.+d[i,j])
  loc=(i[:,None]*n+i[None,:]).ravel()
  U=np.bincount(loc,weights=R.ravel(),minlength=n*n).reshape(n,n)
  V=np.bincount(loc,weights=(R*H).ravel(),minlength=n*n).reshape(n,n)
  return U/64.,V

def _update(par,prior,C0,other,F,W,Z,m,O,U,T):
  P,L,S,noise=par
  p,l,s=F
  H0,v0,n0=prior
  fs=[1.,l,s,l*s]
  df=[1.,11.,3.,33.]
  eff=1.
  if m>1:
    eff=2.5
  E,vv=[],[]
  pool=(9.*C0[0]+5.*other[0])/eff**.4
  for j in range(4):
    R=Z[0].T@(W*fs[j])@Z[0]
    A=P[j]+(P[j]@R@P[j])/(m*df[j])
    A=(A+A.T)*.5
    E.append(A)
    D=T@A@T
    v=max(1.e-5,np.trace(D)/15.)
    vv.append(v)
    pool=pool+df[j]*D/v
  C=_norm(pool)
  P1=[]
  for j in range(4):
    k=eff*df[j]
    h=[3.,2.5,2.,4.][j]
    H=(k*(U@E[j]@U.T)+h*H0[j])/(k+h)
    v=(k*vv[j]+1.2*v0[j])/(k+1.2)
    w=k/(k+17.)
    if j==0 and m==1:
      H,w=H0[j],0.
    A=(1.-w)*(O@H@O.T+v*C)+w*E[j]
    P1.append(.16*P[j]+.84*A)
  shapes=[C]
  for j in range(1,3):
    if j==1:
      A,f,k=L,p[1]+s*p[3],60.
    if j==2:
      A,f,k=S,p[2]+l*p[3],180.
    R=Z[j].T@(W*f)@Z[j]
    D=k*A+(A@R@A)/m
    D=D+(10.*C0[j]+6.*other[j])/eff**.4
    shapes.append(_norm(.18*A+.82*_norm(D)))
  r=9./eff**.4
  target=.48*n0+.52*noise.mean()
  delta=noise*noise*(Z[0].T@np.diag(W))/m
  n1=noise+.75*(delta+r*(target-noise))/(Z[0].sum(axis=0)+r)
  return (P1,shapes[1],shapes[2],np.maximum(n1,.05)),shapes

def _root(A):
  d,V=la.eigh((A+A.T)*.5)
  return (V*np.sqrt(np.maximum(d,0.)))@V.T

def _kron(a,b):
  return (a[:,None,:,None]*b[None,:,None,:]).reshape(len(a)*len(b),-1)

def _joint(par,x,a,d,mix):
  f=np.zeros((15,12,4,8,2))
  f[x[:,0],x[:,1],x[:,2]]=d+a[:,None,:]/8.
  f=f.reshape(180,32,2)
  H=np.eye(8)-.125
  L=[_root(p[1]) for p in par]
  S=[_root(p[2]) for p in par]
  T=[np.ones((32,1)),_kron(S[0],np.ones((8,1))),
     _kron(np.ones((4,1)),H),_kron(S[1],H)]
  G=[np.zeros((480,480)) for i in range(4)]
  for g in range(2):
    P=[_root(par[i//2][0][g+2*(i%2)]) for i in range(4)]
    for lo,hi,wt in [(0,15,.48),(0,3,.52),(3,15,.52)]:
      A=[p[:,lo:hi] for p in P]
      U,reg=[],[]
      nu=[13.,44.-23.*(hi==3)][g]
      for i in range(4):
        B=np.ones((12,1))
        if g==1:
          B=L[i//2]
        R=_kron(A[i],B)
        Z=np.concatenate([math.sqrt(mix[j])*(R.T@f[:,:,j]@T[i])
                          for j in range(2)],axis=0)
        scale=nu+(Z*Z).sum()/[1.,3.,7.,21.][i]
        U.append((T[i]@Z.T)/math.sqrt(scale))
        reg.append(nu/scale)
      for i in range(4):
        for j in range(4):
          if g==0 or i//2<=j//2:
            h=g*(1+i//2+2*(i//2<j//2))
            C=U[i]@U[j].T
            if i==j:
              C+=reg[i]*(T[i]@T[i].T)
            G[h]+=wt*_kron(A[i]@A[j].T,C)
  return G,L[0]@L[1].T

def _gram(x,z,par,G,V):
  i=((x[:,0]*4+x[:,2])*8+x[:,3])[:,None]
  j=(z[:,0]*4+z[:,2])*8+z[:,3]
  l,r=x[:,1,None],z[:,1]
  h,k=i//96,j//96
  K=G[0][i,j]
  if len(G)>6:
    s,t=G[6][h,l],G[6][k,r]
    A=G[0].reshape(5,96,480).mean(axis=1)
    B=A.reshape(5,5,96).mean(axis=2)
    K*=s*t
    K+=(1.-s)*t*A[h,j]+s*(1.-t)*A[k,i]+(1.-s)*(1.-t)*B[h,k]
  K+=G[1][i,j]*par[0][1][l,r]+G[2][i,j]*par[1][1][l,r]
  K+=G[3][i,j]*V[l,r]+G[3].T[i,j]*V.T[l,r]
  n=np.maximum(0.,par[0][3]-par[1][3]/8.)
  K+=((i//8==j//8)*(l==r))*n[x[:,0],None]
  if len(G)>4:
    K+=(h==k)*G[4][h,i%96,j%96]*G[5][h,l,r]
  return K

def _scatter(a,p):
  d=a*a
  s=np.bincount(p,weights=d)/np.maximum(1,np.bincount(p))
  return np.minimum(d/(1.e-9+s[p]),16.)

def _error(b,p,i,q,par):
  m=np.bincount(i,weights=b)
  d=b-(m/np.bincount(i))[i]
  return (.35*par[1][3][p]*(_scatter(d,p)-1.),
          .73*par[0][3][q]*np.maximum(_scatter(m,q)-1.2,0.))

def _local(raw,Y,par,G,V,g,w):
  mask=raw[:,0]//3==g
  x,y=raw[mask],Y[mask]
  p=x[:,0]%3
  Z=np.eye(3)[p]
  base=_gram(x,x,par,G,V)+np.diag(par[1][3][x[:,0]])
  v=[1400.,88.,46.,62.,26.,25.,30.,62.]
  rho=[.3,.48,.42,.32,.4,.26,.34,.14]
  P0=[v[i]*(rho[i]+(1.-rho[i])*np.eye(3)) for i in range(8)]
  k=slice(96*g,96*g+96)
  mix,nt,u=np.array([.8,.2]),16,.16
  if g==0:
    P0[0]=500.+26.*np.eye(3)+12.*_same([0,1,1])
  if g>0:
    mix,nt,u=np.array([.36,.64]),9,.44
    M=G[3][k,k]
    D=[G[0][k,k],G[1][k,k]+G[2][k,k]+(M+M.T)*np.trace(V)/12.]
    S=[np.ones((4,4))*.25,np.eye(4)-.25]
    B=[np.ones((8,8))*.125,np.eye(8)-.125]
    for j in range(8):
      H=_kron(S[(j//2)%2],B[j//4])
      A=D[j%2].reshape(3,32,3,32)*H[None,:,None,:]
      P0[j]=(1.-w*w)*(.17*P0[j]+.83*A.sum(axis=3).sum(axis=1)/(32.*w*w))
  P=P0
  C0=[_norm(np.eye(k)) for k in (12,4,8)]
  for j in range(2):
    C0[j]=(1.-u)*C0[j]+u*par[0][j+1]
  C=C0
  X=[np.eye(len(C[j]))[x[:,j+1]] for j in range(3)]
  df=[1.,11.,3.,33.,7.,77.,21.,231.]
  for step in range(nt):
    l,s,b=[C[j][x[:,j+1,None],x[None,:,j+1]] for j in range(3)]
    F=[1.,l,s,l*s,b,l*b,s*b,l*s*b]
    A=[D[p[:,None],p] for D in P]
    K=base.copy()
    for j in range(8):
      K+=A[j]*F[j]
    B=_inverse(K)
    a=B@y
    W=(a*mix)@a.T-B
    if step==3:
      q,i=np.unique((x[:,0]*12+x[:,1])*4+x[:,2],return_inverse=True)
      e,h=_error(a[:,0],x[:,0],i,q//48,par)
      base+=.65*(np.diag(e)+(i[:,None]==i)*h[i])
    PN=[]
    for j in range(8):
      h=[5.,3.,2.,5.,3.,7.,5.,14.][j]
      R=Z.T@(W*F[j])@Z
      D=P[j]+.85*(P[j]@R@P[j]+h*(P0[j]-P[j]))/(df[j]+h)
      PN.append((D+D.T)*.5)
    CN=[]
    for j in range(3):
      bit=2**j
      R=sum(A[t]*F[t-bit] for t in range(8) if t//bit%2)
      R=X[j].T@(W*R)@X[j]
      h=[27.,38.,28.][j]
      D=(1152./len(C[j]))*C[j]+C[j]@R@C[j]+h*C0[j]
      CN.append(_norm(.2*C[j]+.8*_norm(D)))
    P,C=PN,CN
  T=[np.ones((32,32)),_kron(C[1],np.ones((8,8))),
     _kron(np.ones((4,4)),C[2]),_kron(C[1],C[2])]
  G[0][k,k]+=sum(_kron(P[2*j],T[j]) for j in range(4))
  return sum(_kron(P[2*j+1],T[j]) for j in range(4)),C[0]

def _slopes(x,G,J,a,w):
  p=x[:,0]
  i=(p*4+x[:,2])*8+x[:,3]
  h=p//3
  Z=np.eye(60)[h*12+x[:,1]]-(h[:,None]==np.arange(60)//12)/12.
  F=(G[0][:,i]@a).reshape(5,96,2)
  F=(F-F.mean(axis=1)[:,None,:]).reshape(480,2)[i]
  t=np.minimum((1.-w*w)/.34,1.15)
  t[0]=.84
  C=(.065*np.eye(5)+.024*_same([0,1,1,1,1]))*t[:,None]*t
  D=2.*_kron(_inverse(C),np.eye(12))
  b=np.zeros(60)
  for j in range(2):
    H=Z*F[:,j,None]
    D+=H.T@la.cho_solve(J,H)
    b+=H.T@a[:,j]
  s=la.cho_solve(la.cho_factor(D),b).reshape(5,12)
  return np.clip(1.+s*np.minimum(t,1.)[:,None],.3,1.7)

def fit(X,y):
  x,rows=_menus(X)
  n=len(x)
  cols=X[:,3]
  seen=np.zeros((n,8))
  seen[rows,cols]=1.
  ii,jj=np.nonzero(seen==0.)
  i,j=np.nonzero(seen)
  raw=np.column_stack((x[i],j))
  p=raw[:,0]
  Y=np.zeros((n,8,2))
  t=np.clip(y,0.,100.)
  z=24.*np.log((t+13.)/(114.-t))+6.5
  Y[rows,cols,0]=y-42.
  Y[rows,cols,1]=z+24.*(y-t)*(1./(t+13.)+1./(114.-t))
  mix=np.array([.36,.64])
  O=np.column_stack((np.arange(15)>=3,np.arange(15)<3))*1.
  U=O.T/np.array([12.,3.])[:,None]
  T=np.eye(15)-O@U
  C0=_priors(T)
  Hm=np.array([[[2500.,2200.],[2200.,2500.]],[[128.,42.],[42.,88.]],
               [[40.,15.],[15.,50.]],[[43.,13.],[13.,43.]]])
  Hd=np.array([[[16.,6.],[6.,16.]],[[13.,5.],[5.,13.]],
               [[16.,6.],[6.,16.]],[[13.,4.],[4.,13.]]])
  priors=[(Hm,[350.,78.,52.,33.],9.),(Hd,[18.,10.,16.,9.],27.)]
  par=[_init(C0,v,O) for v in priors]
  shapes=[C0,C0]
  Z=[np.eye(len(C0[k]))[x[:,k]] for k in range(3)]
  em,ed=0.,0.
  for step in range(14):
    F=[_features(x,x,c) for c in par]
    A=_inverse(_kernel(F[0])+np.diag(par[0][3][x[:,0]]+em))
    B=_inverse(_kernel(F[1])+np.diag(par[1][3][x[:,0]]+ed))
    Q,R=A,7.*B
    if len(ii)>0:
      if step in (0,3,7,13):
        R0,R1=_missing(A,B,Y,ii,jj)
      Q=A-A@R0@A
      R=R-B@R1@B
    a,d=_coeff(A,B,Y)
    if step==6:
      e,h=_error(a[i,0]/8.+d[i,j,0],p,i,x[:,0],par)
      em=.6*h
      ed=.7*np.maximum(0.,np.bincount(i,weights=e)/np.bincount(i))
    if step<13:
      W=(a*mix)@a.T-Q
      V=(d*mix).reshape(n,16)@d.reshape(n,16).T-R
      pm,cm=_update(par[0],priors[0],C0,shapes[1],F[0],W,Z,1,O,U,T)
      pd,cd=_update(par[1],priors[1],C0,shapes[0],F[1],V,Z,7,O,U,T)
      par,shapes=[pm,pd],[cm,cd]
  G,V=_joint(par,x,a,d,mix)
  Y=Y[i,j]
  v=np.array([Y[p==k,0].var() for k in range(15)]).reshape(5,3).mean(axis=1)
  w=np.sqrt(1.-np.clip(.43*(v/v[1:].mean())**2.05,.035,.62))
  w[0]=.19
  s=w[np.arange(480)//96]
  for M in G:
    M*=s[:,None]*s[None,:]
  local=[_local(raw,Y,par,G,V,g,w[g]) for g in range(5)]
  G.append(np.array([a for a,b in local]))
  G.append(np.array([b for a,b in local]))
  N=len(raw)
  r=np.arange(N)
  noise=par[1][3][p]
  for step in range(2):
    K=np.empty((N,N))
    for k in range(0,N,192):
      K[k:k+192]=_gram(raw[k:k+192],raw,par,G,V)
      if step==1:
        K[k:k+192]+=(i[k:k+192,None]==i)*extra[i]
    K[r,r]+=noise
    J=la.cho_factor(K)
    coef=la.cho_solve(J,Y)
    if step==0:
      G.append(_slopes(raw,G,J,coef,w))
      e,extra=_error(coef[:,0],p,i,x[:,0],par)
      noise=noise+e
  return ((par,G,V,coef),(Q,R),(raw,))

def _back(z):
  return 127./(1.+np.exp(np.clip((6.5-z)/24.,-60.,60.)))-13.

def predict(state,X):
  learned,buffers,examples=state
  par,G,V,coef=learned
  raw=examples[0]
  x=np.unique(raw[:,:3],axis=0)
  q,rows=_menus(X)
  z=np.column_stack((q[rows],X[:,3]))
  val=np.empty((len(X),2))
  for i in range(0,len(X),192):
    val[i:i+192]=_gram(z[i:i+192],raw,par,G,V)@coef
  var=0.
  for j in range(2):
    K=_kernel(_features(q,x,par[j]))
    h=np.diag(_kernel(_features(q,q,par[j])))+par[j][3][q[:,0]]
    var=var+[1.,.875][j]*h-[1.,.125][j]*((K@buffers[j])*K).sum(axis=1)
  s=np.sqrt(3.*np.maximum(var[rows],0.))
  t=val[:,1]
  back=(4.*_back(t)+_back(t+s)+_back(t-s))/6.
  w=np.where(z[:,0]<3,.8,.36)
  return np.clip(w*(val[:,0]+42.)+(1.-w)*back,0.,100.)
