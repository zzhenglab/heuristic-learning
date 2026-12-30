import re
import math
from collections import Counter

def atoms(f):
    return frozenset(re.findall('[A-Z][a-z]?',f))

def core(f):
    return atoms(f)-frozenset(('H','O'))

def components(a,r):
    parts=[]
    for p in sorted(set(r)):
        b=a & atoms(p)
        if not b:
            continue
        s={p}
        rest=[]
        for v,w in parts:
            if b&v:
                b=b|v
                s=s|w
            else:
                rest.append((v,w))
        parts=rest+[(b,s)]
    left=a
    result=[]
    for b,s in parts:
        result.append((b,tuple(sorted(s))))
        left=left-b
    for e in sorted(left):
        result.append((frozenset((e,)),()))
    return result

def composition(f):
    stack=[Counter()]
    for s,num in re.findall(r'([A-Z][a-z]?|\(|\))([0-9.]+)?',f):
        if s=='(':
            stack.append(Counter())
        elif s==')':
            if len(stack)>1:
                for e,n in stack.pop().items():
                    stack[-1][e]+=n*float(num or '1')
        else:
            stack[-1][s]+=float(num or '1')
    return stack[0]

def periodic_groups():
    labels=['Li Na K Rb Cs','Be Mg Ca Sr Ba','Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu','Ti Zr Hf','V Nb Ta','Cr Mo W','Mn Tc Re','Fe Ru Os','Co Rh Ir','Ni Pd Pt','Cu Ag Au','Zn Cd Hg','B Al Ga In Tl','C Si Ge Sn Pb','N P As Sb Bi','S Se Te','F Cl Br I']
    return {x:i for i,s in enumerate(labels) for x in s.split()}

def nominal():
    buckets=[(1,'Li Na K Rb Cs H Ag Tl'),(2,'Be Mg Ca Sr Ba Zn Cd Hg Cu Ni Co Pd Pt Fe Mn Eu Yb Pb'),(3,'B Al Ga In Sc Y La Pr Nd Pm Sm Gd Tb Dy Ho Er Tm Lu Cr Bi Rh Au'),(4,'Ti Zr Hf Sn Si Ge Ce Ru Ir C'),(5,'V Nb Ta P As Sb N'),(6,'Mo W S Se Te'),(-1,'F Cl Br I'),(-2,'O')]
    return {e:k for k,s in buckets for e in s.split()}

def oxidation(v,e,n):
    if v['O']<=0 or v[e]<=0:
        return None
    q=-sum(v[x]*n.get(x,3) for x in sorted(v) if x!=e)/v[e]
    return max(-2,min(9,round(q*2)/2))

def context(a,v,e,group,n):
    total=max(0.001,sum(v[x] for x in sorted(a)))
    oxygen=round(v['O']/total,2)
    frac=round(v[e]/total,2)
    charge=oxidation(v,e,n)
    others=sorted(a-{e})
    families=sorted(group.get(x,-1) for x in others)
    keys=[('composition',frac,oxygen),('families',tuple(families)),('charge',charge)]
    for i,x in enumerate(others):
        keys.append(('oxygen',x,oxygen))
        keys.append(('fraction',x,frac))
        keys.append(('valence',x,charge))
        for y in others[i+1:]:
            keys.append(('two',x,y))
    role=0 if frac<0.055 else (1 if frac<0.18 else 2)
    major=tuple(x for x in others if v[x]/total>=0.18)
    if major and (role<2 or len(major)<len(others)):
        keys.append(('host',major,role))
        keys.append(('matrix',major,oxygen))
        keys.append(('motif',tuple(sorted(set(families))),oxygen))
    return keys

def fit(train):
    counts={}
    shared={}
    group=periodic_groups()
    n=nominal()
    for f,rs in train:
        ox='O' in atoms(f)
        a=core(f)
        v=composition(f)
        for r in rs:
            for b,p in components(a,r):
                g=shared.setdefault((b,p),(b,p))
                for e in sorted(b):
                    for k in [(ox,e,None),(None,e,None)]+[(ox,e,x) for x in sorted(a-{e})+context(a,v,e,group,n)]:
                        row=counts.setdefault(k,{})
                        row[g]=row.get(g,0)+1
    return counts,0,0

def predict(state, formula):
    ox='O' in atoms(formula)
    a=core(formula)
    group=periodic_groups()
    val=nominal()
    v=composition(formula)
    score={}
    groups={}
    for e in sorted(a):
        c=state.get((ox,e,None),state.get((None,e,None),{}))
        total=sum(c.values())
        others=[state.get((ox,e,x),{}) for x in sorted(a-{e})]
        near=[state.get((ox,e,x),{}) for x in context(a,v,e,group,val)]
        values={}
        for g,n in c.items():
            b,p=g
            if not b<=a:
                continue
            base=n/total
            lift=sum(math.log(1+d.get(g,0)/(8*base)) for d in others)
            local=sum(math.log(1+d.get(g,0)/(5*base)) for d in near)
            values[g]=math.log(base)+0.52*lift/max(1,len(others)**0.5)+0.85*local/max(3,len(near)**0.75)
        single=frozenset((e,))
        if not any(b==single for b,p in values):
            values[(single,())]=max(values.values(),default=0)-4
        norm=max(values.values())
        for g,weight in values.items():
            b,p=g
            score[g]=score.get(g,0)+weight-norm
            groups.setdefault(b,set()).add(p)
    best={b:min(opts,key=lambda p:(-score[(b,p)],p)) for b,opts in groups.items()}
    memo={frozenset():(0,())}
    def solve(t):
        if t in memo:
            return memo[t]
        e=min(t)
        options=[]
        for b,p in best.items():
            if e in b and b<=t:
                v,z=solve(t-b)
                options.append((v+score[(b,p)],tuple(sorted(z+p))))
        memo[t]=min(options,key=lambda u:(-u[0],u[1]))
        return memo[t]
    return list(solve(a)[1])
