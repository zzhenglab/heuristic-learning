import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk
from sklearn.ensemble import ExtraTreesRegressor
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem import rdPartialCharges

_DIM = 131072
_PAT = tuple(Chem.MolFromSmarts(s) for s in (
    "[CX3](=O)[O;H1,-1]",
    "[S,P](=O)[O;H1,-1]",
    "[n;H1,-1]1nnnc1",
    "[N;X3;+0;!$(N-[a]);!$(N-[N,O,S,P]);!$(N-C=[O,N,S]);!$(N-C=C)]",
    "[N;X4;+1]",
    "[CX3](=[N;X2,X3;!$(N-[O,N])])[NX3]",
    "[N;X3;H1,H2;+0;!$(N-[a]);!$(N-[N,O,S,P]);!$(N-C=[O,N,S])]",
    "[n;H0;+0]",
    "[O;H1]-[c]",
    "[O;H1]-[C;X4]",
    "[N;H1,H2]-[c]",
    "[NX3]-[CX3](=O)",
    "[NX3]-S(=O)=O",
    "[NX3]-[CX3](=O)-[NX3]",
    "[CX3](=O)[OX2H0]",
    "[OX2H0]([#6])[#6]",
    "[#6]#[N]",
    "[nH]",
    "[C;X4]-[F]",
    "[CX4](F)(F)F",
    "[c]-[F,Cl,Br,I]",
    "[#6]-[Cl,Br,I]",
    "[N;X3;H0;!$(N-C=[O,N,S]);!$(N-[a]);!$(N-S)]",
    "[N;R;X3;!$(N-C=[O,N,S]);!$(N-S)]",
    "[N;X3]-[C;X4]-[C;X4]-[O,N]",
    "[N;X3]-[C;X4]-[C;X4]-[F,Cl]",
    "[n;H0]1ccccc1",
    "[n;H0]1[c,n][c,n][c,n][c,n]1",
    "[S;X2]",
    "[S;X4](=O)(=O)",
    "[C;H3]",
    "[C;H2;!R]",
    "[cH]",
    "[c]-[c]",
    "[#6]=[O]",
    "[O,N;H1,H2]-[#6]-[#6]-[O,N;H0]",
    "[O,N;H1,H2]-[#6]-[#6]-[#6]-[O,N;H0]",
    "[N;H1,-1]([S](=O)=O)-[c]",
    "[N;H1,-1]([S](=O)=O)-[C,S](=O)",
    "[N,n;H1,-1]([C,c](=O))[C,c](=O)",
    "[n;H0]1c[n;H1,X3]cc1",
    "[n;H0]1ccc([N;X3;!$(N-C=O);!$(N-S)])cc1",
    "[c]-[N+](=O)[O-]",
    "[n;H1,-1]1nncn1",
    "[CX3](=O)[NX3][OX2H1]",
    "[n;H0]1c([N;X3;!$(N-C=O);!$(N-S)])cccc1",
    "[CX3](=[N]-[O;H1,-1])[N;H1,H2]",
    "[N;+0]-[O;H1,-1]",
    "[C;X4]-[N;X3;H2]",
    "[N;H1,H2]-[c](:[n]):[n]",
))
_HB = tuple(Chem.MolFromSmarts(s) for s in (
    "[N,O;H1,H2]-c:c-[O;H0]",
    "[N,O;H1,H2]-c:c-[C,S]=O",
    "[N,O;H1,H2]-C(=O)-[N,O]-c:[n;H0]",
    "[N,O;H1,H2]-C(=O)-c:[n;H0]"
))
_SCALE = np.array([
    2.,65.,2.5,5.,75.,7.,2.6,.8,1.15,1.45,
    1.9,3.1,1.6,4.,4.,19.,2.7,2.8,2.7,3.7,3.2,2.4
])
_C = len(_SCALE)
_POWER = (.77,.70,.50,.65,.77)
_KERNEL = (
    (.146/125.,.169),(.049/165.,.083),(.030/320.,.062),
    (.030/55.,.038),(.049/32.,.054)
)

def _mol(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None or not m.GetNumHeavyAtoms():
        return Chem.MolFromSmiles("C")
    if "." in s:
        m = max(Chem.GetMolFrags(m,asMols=True),
                key=lambda a:a.GetNumHeavyAtoms())
    return m

def _ion(delta):
    return min(2.8,math.log10(1.+10.**min(5.,delta)))

def _env(m,at,nums,hits,pol):
    d = Chem.GetDistanceMatrix(m)
    z = np.asarray(nums)
    ar = np.array([a.GetIsAromatic() for a in at])
    halo = (z==9) | (z==17) | (z==35) | (z==53)
    het = (z==7) | (z==8) | (z==15) | (z==16)
    aza = (z==7) & ar
    co = [t[0] for t in hits[34]]
    cn = [t[0] for t in hits[16]]
    amide = [t[0] for t in hits[11] if at[t[0]].GetTotalNumHs()]
    rings = m.GetRingInfo().AtomRings()
    sites = {}
    hyd = drive = solv = 0.
    cnt = np.count_nonzero
    for t in hits[3]:
        i = t[0]
        a = at[i]
        r = d[i]
        deg = a.GetDegree()
        p0 = 10.35+.42*a.IsInRing()-.67*(deg>=3)
        pk = p0-.82*cnt((r==2) & ar & (z==6))
        pk -= 2.3*cnt((r==2) & (het | halo))
        pk -= 1.6*sum(r[j]==2 for j in co)
        pk -= 2.5*sum(r[j]==2 for j in cn)
        pk -= .84*cnt((r==3) & het)
        pk -= 1.20*cnt((r==3) & halo)
        pk -= .26*cnt((r==4) & het)
        pk -= .39*cnt((r==4) & halo)
        cyc = 0.
        for ring in rings:
            if i in ring and len(ring) in (5,6):
                pk -= .62*sum(het[j] and r[j]==3 for j in ring)
                if deg==3 and all(z[j]==6 and not ar[j] for j in ring if j!=i):
                    cyc = max(cyc,1. if len(ring)==5 else .65)
        adj = max((max(0.,1.-.55*abs(r[j]-3.)) for j in amide),default=0.)
        pk += .34*adj+.20*cyc
        boost = .60 if deg==2 else .23 if deg==1 else .28
        delta = pk-7.4+boost*min(1.,max(0.,1.-(p0-pk)))
        drive = max(drive,math.log10(1.+10.**delta))
        b = _ion(pk-7.4)
        solv = max(solv,min(1.,max(0.,b-1.2))*(.69*adj+.16*cyc))
        sites[i] = b
        shield = sum(max(0,t.GetDegree()-2) for t in a.GetNeighbors())
        hyd = max(hyd,b*(.5*a.GetTotalNumHs())**1.4/(1.+.3*shield))
    for k,value in ((4,2.4),(5,2.65),(40,.26),(41,1.95),(45,.14)):
        for t in hits[k]:
            i = t[0]
            sites[i] = max(sites.get(i,0.),value)
    poly = 0.
    for i,bi in sites.items():
        for j,bj in sites.items():
            if j>i:
                sep = d[i,j]
                second = min(bi,bj)-5./max(1.,sep-1.)
                spread = 1.+.8*min(1.,max(0.,(sep-6.)/9.))
                poly = max(poly,min(1.85,second)*spread)
    bs = list(sites.values())
    bp = max(bs,default=0.)
    weak = [.28*bool(hits[39]),2.65*bool(hits[38]),.12*bool(hits[44])]
    for group in (37,8):
        for t in hits[group]:
            r = d[t[-1]]
            delta = -2.2 if group==37 else -2.65
            delta += (2.05 if group==37 else .90)*cnt((r==1) & aza)
            delta += 1.06*cnt((r==1) & ar & ((z==8) | (z==16)))
            delta += .68*cnt((r==2) & aza)
            delta += .79*cnt((r==3) & aza)
            delta += .69*cnt((r==2) & halo)
            delta += .32*cnt(((r==3) | (r==4)) & halo)
            delta += 1.15*sum(r[j] in (2,4) for j in co)
            delta += 1.55*sum(r[j] in (2,4) for j in cn)
            delta += sum(2.4 if r[v[0]] in (1,3) else .85
                         for v in hits[42] if r[v[0]]<=3)
            weak.append(_ion(delta))
    ah = max(2.*bool(hits[1]),1.1*bool(hits[2] or hits[43]))
    tail = 0.
    for t in hits[0]:
        r = d[t[0]]
        strength = 2.64+.51*cnt((r==1) & ar)
        strength += .89*cnt((r==2) & (het | halo))
        strength += .30*cnt((r==3) & (het | halo))
        branch = max(0,cnt(r==2)-1)+.5*max(0,cnt(r==3)-1)
        donors = sum(2<=r[j]<=5 and at[j].GetTotalNumHs()>0 for j in pol)
        access = 1./(1.+.28*branch+.22*donors)
        ah = max(ah,access*min(3.8,strength))
        far = r>8
        oil = max(0,cnt(far & ((z==6) | halo))-cnt(far & het))
        span = max(0.,r.max()-10.)/14.+oil/24.
        tail = max(tail,access*min(2.,span))
    local = [sum(bs),sum(weak),len(bs),drive,d.max(),d.mean(),10.*d.max()/len(z)]
    if pol:
        near = d[:,pol].min(axis=1)
        pp = d[np.ix_(pol,pol)]
        local.extend([
            near.max(),near.mean(),cnt(near>=3),cnt(near>=4),
            pp.max(),pp.mean(),.5*cnt((pp>=3) & (pp<=5)),cnt(ar & (near>=3))
        ])
    else:
        local.extend([6.,5.,len(z),len(z),0.,0.,0.,ar.sum()])
    rdPartialCharges.ComputeGasteigerCharges(m)
    ch = np.array([a.GetDoubleProp("_GasteigerCharge") for a in at])
    np.nan_to_num(ch,copy=False,nan=0.,posinf=0.,neginf=0.)
    ch *= 10.
    local.extend([abs(ch).sum(),ch.std(),(ch**2).sum()])
    for mask in (z==7,z==8,z==6,aza):
        g = ch[mask]
        local.extend([g.min(),g.max(),g.mean()] if g.size else [0.]*3)
    return bp,max(weak),hyd,poly,ah,tail,drive,solv,local

def _desc(m):
    at = list(m.GetAtoms())
    nums = [a.GetAtomicNum() for a in at]
    heavy = max(m.GetNumHeavyAtoms(),1)
    n,o = nums.count(7),nums.count(8)
    lp,mr = rd.CalcCrippenDescriptors(m)
    tpsa = rd.CalcTPSA(m)
    hbd,hba = rd.CalcNumHBD(m),rd.CalcNumHBA(m)
    rot = rd.CalcNumRotatableBonds(m)
    ar = rd.CalcNumAromaticRings(m)
    sp3 = rd.CalcFractionCSP3(m)
    charge = Chem.GetFormalCharge(m)
    hits = [m.GetSubstructMatches(p) for p in _PAT]
    q = [len(h) for h in hits]
    acid = min(2.,q[0]+q[1]+q[2]+q[43])
    base = min(2.5,q[3]+q[4]+q[5])
    pol = [i for i,z in enumerate(nums) if z in (7,8,15,16)]
    bp,weak,hyd,poly,ah,tail,drive,solv,local = _env(m,at,nums,hits,pol)
    ap = max(2.65*min(1.,acid),weak)
    nh = sum(a.GetTotalNumHs() for a in at if a.GetAtomicNum() in (7,8))
    burden = max(0.,hbd-2.)+max(0.,(tpsa-95.)/45.)
    excess = min(2.,bp+ap)*min(2.,.42*burden)
    donor = min(4.,max(0.,nh+min(1.,bp)-min(1.,acid)-4.))
    hydration = donor*min(1.5,max(0.,(tpsa-65.)/60.))
    hydration *= .35+.65*min(1.,bp/1.5)
    prior = (.86+.56*min(7.5,max(-2.5,lp))
             -.80*min(1.,acid)-.15*min(1.,base)
             -.325*bp-.66*weak-.31*hyd-.42*poly
             -.135*excess-.40*min(2.,q[47])-.215*hydration
             -.31*ah-.53*tail-.43*max(0.,acid-1.))
    if ar and hbd:
        h = min(2,hbd,sum(len(m.GetSubstructMatches(p)) for p in _HB))
        prior += h*(.16+.17*(h>1)+.25*bool(q[13]))/(1.+bp+ap)
    weight = .92*min(1.,max(0.,(drive-1.85)/1.60))
    weight /= (1.+.40*max(0,len(pol)-1))*(1.+.12*max(0,heavy-14))
    weight *= (1. if q[6] else .65)/(1.+ap+.55*poly)
    weight = max(weight,solv/(1.+.10*max(0,heavy-22)+.7*ap+.7*poly))
    hh = max(-1.5,min(4.5,lp-drive))
    prior += weight*max(-2.2,min(.8,hh-prior))
    core = [
        lp,tpsa,hbd,hba,mr,rot,ar,sp3,acid,base,q[6],q[7],
        charge,n,o,heavy,bp,ap,hyd,excess,ah,tail
    ]
    aromatic = sum(a.GetIsAromatic() for a in at)
    asa = rd.CalcLabuteASA(m)
    extra = [
        prior,weak,poly,burden+.5*hydration,lp-.73*bp-.90*ap-.52*poly,
        bp*ap,bp+ap,rd.CalcExactMolWt(m),asa,rd.CalcNumRings(m),
        rd.CalcNumSaturatedRings(m),rd.CalcNumHeterocycles(m),
        rd.CalcNumHeteroatoms(m),rd.CalcNumBridgeheadAtoms(m),
        rd.CalcNumSpiroAtoms(m),sum(a.IsInRing() for a in at),aromatic,
        nums.count(6),nums.count(9),nums.count(15),nums.count(16),
        nums.count(17),nums.count(35),nums.count(53),
        sum(max(a.GetFormalCharge(),0) for a in at),
        sum(max(-a.GetFormalCharge(),0) for a in at),
        abs(charge),n+o,nh,tpsa/heavy,10.*aromatic/heavy,10.*(n+o)/heavy,
        10.*mr/heavy,10.*lp/heavy,10.*rot/heavy,10.*tpsa/max(asa,1.),
        ar-sp3,hba+hbd,min(1.,acid),min(1.,base),
        min(1.,acid)*min(1.,base),lp-1.2*min(1.,acid)-.7*min(1.,base),
        lp-.012*tpsa,lp-.25*hbd
    ]
    v = list(rd.SlogP_VSA_(m))+list(rd.SMR_VSA_(m))+list(rd.PEOE_VSA_(m))
    return core+extra+local+q+[a/8. for a in v],pol

def _features(smiles):
    lists = [([],[],[0]) for _ in _POWER]
    rows = []
    for s in smiles:
        m = _mol(s)
        row,pol = _desc(m)
        rows.append(row)
        fps = (
            rd.GetHashedMorganFingerprint(m,2,nBits=_DIM),
            rd.GetHashedMorganFingerprint(m,2,nBits=_DIM,useFeatures=True),
            rd.GetHashedAtomPairFingerprint(m,nBits=_DIM,maxLength=10),
            rd.GetHashedTopologicalTorsionFingerprint(m,nBits=_DIM),
            rd.GetHashedMorganFingerprint(
                m,3,nBits=_DIM,fromAtoms=pol) if pol else None
        )
        for fp,(v,i,p) in zip(fps,lists):
            if fp is not None:
                counts = fp.GetNonzeroElements()
                i.extend(counts.keys())
                v.extend(counts.values())
            p.append(len(v))
    x = np.asarray(rows,dtype=np.float64)
    np.nan_to_num(x,copy=False,nan=0.,posinf=0.,neginf=0.)
    mats = []
    for (v,i,p),exponent in zip(lists,_POWER):
        values = np.asarray(v,dtype=np.float64)
        np.power(values,exponent,out=values)
        a = csr_matrix((values,np.asarray(i,dtype=np.int32),
                        np.asarray(p,dtype=np.int32)),shape=(len(rows),_DIM))
        a.sort_indices()
        mats.append(a)
    return x,tuple(mats)

def _norm2(a):
    return np.asarray(a.multiply(a).sum(axis=1)).ravel()

def _sparse_dot(a,bt,training):
    if not training:
        return (a @ bt).toarray()
    freq = np.diff(bt.indptr)
    common = freq*6 >= a.shape[0]
    rare = bt[(freq>0) & ~common]
    g = (rare.T @ rare).toarray(order="F")
    if common.any():
        h = bt[common].toarray().T
        g = dsyrk(1.,h,beta=1.,c=g,lower=1,overwrite_c=1)
    return g

def _distance(g,a,b):
    g *= -2.
    g += np.einsum("ij,ij->i",a,a)[:,None]
    g += np.einsum("ij,ij->i",b,b)[None,:]
    np.maximum(g,0.,out=g)

def _kernel(x,fps,train,packed,training=False):
    u,v = x[:,:_C],train[:,:_C]
    g = u @ v.T
    k = 1.+.038*g
    _distance(g,u,v)
    np.sqrt(g,out=g)
    g *= 1.18
    m = np.exp(-g)
    g += 1.
    m *= g
    k += .284*m
    del g,m
    a,b = x[:,_C:],train[:,_C:]
    g = a @ b.T
    k += (.098/a.shape[1])*g
    _distance(g,a,b)
    g *= -.72/a.shape[1]
    np.exp(g,out=g)
    k += .096*g
    del g
    for cols,factor,weight in (
        ([0],1.25,.109),
        ([0,15,16,17,18,19,20,21],1.05,.076)
    ):
        g = cdist(u[:,cols],v[:,cols],metric="sqeuclidean")
        g *= -factor
        np.exp(g,out=g)
        k += weight*g
        del g
    if training:
        k = np.asfortranarray(k)
    for a,(bt,bb),(ca,ct) in zip(fps,packed,_KERNEL):
        aa = bb if training else _norm2(a)
        g = _sparse_dot(a,bt,training)
        k += ca*g
        denom = np.empty_like(g)
        np.add(aa[:,None],bb[None,:],out=denom)
        denom -= g
        np.maximum(denom,1.e-12,out=denom)
        g /= denom
        k += ct*g
        del denom,g
    return k

def _tree_features(raw,fps,cols):
    return np.column_stack((raw,fps[0][:,cols].toarray())).astype(
        np.float32,copy=False)

def _pack_tree(est):
    t = est.tree_
    split = t.children_left>=0
    remap = np.empty(t.node_count,dtype=np.int32)
    remap[split] = np.arange(np.count_nonzero(split),dtype=np.int32)
    remap[~split] = -1-np.arange(np.count_nonzero(~split),dtype=np.int32)
    return (
        t.feature[split].astype(np.int32),t.threshold[split].copy(),
        remap[t.children_left[split]],remap[t.children_right[split]],
        t.value[~split,0,0].copy()
    )

def _forest_predict(forest,z):
    result = np.zeros(len(z),dtype=np.float64)
    rows = np.arange(len(z))
    for feature,threshold,left,right,values in forest:
        if not len(feature):
            result += values[0]
            continue
        node = np.zeros(len(z),dtype=np.int32)
        active = rows
        while len(active):
            j = node[active]
            nxt = np.where(z[active,feature[j]]<=threshold[j],left[j],right[j])
            node[active] = nxt
            active = active[nxt>=0]
        result += values[-1-node]
    return result/len(forest)

def fit(smiles, y):
    raw,fps = _features(smiles)
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0),.75)
    scale[:_C] = _SCALE
    x = np.clip((raw-center)/scale,-5.5,5.5)
    residual = np.asarray(y,dtype=np.float64).ravel()-raw[:,_C]
    packed = tuple((a.T.tocsr(),_norm2(a)) for a in fps)
    k = _kernel(x,fps,x,packed,True)
    k.flat[::len(x)+1] += .126
    cf = cho_factor(k,lower=True,overwrite_a=True,check_finite=False)
    w = cho_solve(cf,residual,check_finite=False)
    del cf,k
    freq = np.diff(packed[0][0].indptr)
    cols = np.argsort(-freq,kind="stable")[:64].astype(np.int32)
    z = _tree_features(raw,fps,cols)
    model = ExtraTreesRegressor(
        n_estimators=64,max_features=.25,min_samples_leaf=2,
        bootstrap=False,n_jobs=1,random_state=41823
    )
    model.fit(z,residual)
    forest = tuple(_pack_tree(t) for t in model.estimators_)
    return center,scale,x,packed,w,cols,forest

def predict(state, smiles):
    center,scale,train,packed,w,cols,forest = state
    out = np.empty(len(smiles),dtype=np.float64)
    for start in range(0,len(smiles),384):
        end = min(start+384,len(smiles))
        raw,fps = _features(smiles[start:end])
        x = np.clip((raw-center)/scale,-5.5,5.5)
        k = _kernel(x,fps,train,packed)
        pred = raw[:,_C].copy()
        pred += .876*np.einsum("ij,j->i",k,w)
        del k
        z = _tree_features(raw,fps,cols)
        pred += .124*_forest_predict(forest,z)
        pred += .06*np.exp(-21.*x[:,15]**2)
        neutral = .86+.56*np.clip(raw[:,0],-2.5,7.5)
        exposure = np.minimum(1.,raw[:,21]/1.6)**4
        exposure *= np.minimum(1.,raw[:,5]/12.)**2
        exposure *= np.clip(raw[:,0]/6.,0.,1.)**2
        pred -= .84*exposure*np.clip(pred-neutral+raw[:,20],0.,1.8)
        out[start:end] = np.clip(pred,-1.5,4.5)
    return out
