from itertools import combinations

def relation(g,p,q):

    def stamp(u,v):
        return (g.colors(u), g.colors(v), tuple(int(g.steps[i,j]) for i in u for j in v))
    return min(stamp(x,y) for a,b in ((p,q),(q,p)) for x in (a,a[::-1]) for y in (b,b[::-1]))

NOISE = .104

def extend(f):
    g = f.graph

    for j,t in f.vol.items():
        for i in g.near[j]:
            f.add(70,g.colors((j,i)),t*f.b[j,i],.036)
        for i,k in combinations(g.near[j],2):
            f.add(71,g.key((i,j,k)),t*f.a[i,j,k],.042)

    for p in g.bends:
        i,j,k = p
        key = g.key(p)
        a,b,q = f.b[i,j],f.b[j,k],f.a[p]
        f.add(72,key,a*b*q,.018)
        f.add(73,key,a*b*(a+b),.009)
        for l in g.near[j]:
            if l in (i,k):
                continue
            key2 = (key,g.c[l])
            t = f.b[j,l]
            f.add(74,key2,t*q,.055)
            f.add(75,key2,t*q*q,.012)
            f.add(76,key2,t*a*b,.004)
        for path in (p,p[::-1]):
            for l in g.near[path[0]]:
                if l in p:
                    continue
                t = f.a[l,path[0],j]
                f.add(77,g.colors(path+(l,)),q*q*t,.011)

    for p,q in combinations(g.bends,2):
        sep = g.steps[p[1],q[1]]
        if sep > 1:
            continue
        key = relation(g,p,q)
        x,y = f.a[p], f.a[q]
        if sep == 0 or p[1] not in q or q[1] not in p:
            f.add(78,key,x*y,.085 if sep == 0 else .041)
        if sep == 0:
            f.add(79,key,x*y*(x+y),.013)
            common = set(p).intersection(q)-{p[1]}
            for i in common:
                f.add(80,key,x*y*f.b[p[1],i],.009)

    def add_pair(p,q,kind,fac,x,y,lo,hi):
        d = min(int(g.steps[i,j]) for i in p for j in q)
        if lo <= d <= hi:
            f.add(kind,relation(g,p,q),x*y,fac*(.54**(d-lo)))

    for p,q in combinations(g.edges,2):
        add_pair(p,q,81,.024,f.b[p],f.b[q],2,5)
    for p in g.edges:
        for q in g.bends:
            add_pair(p,q,82,.021,f.b[p],f.a[q],1,3)
    for p,q in combinations(g.bends,2):
        if g.steps[p[1],q[1]] >= 2:
            add_pair(p,q,83,.023,f.a[p],f.a[q],0,2)

    for p,q in combinations(f.rot,2):
        _,s,planar = f.rot[p]
        _,t,other = f.rot[q]
        d = min(int(g.steps[i,j]) for i in p[1:3] for j in q[1:3])
        if d > 2:
            continue
        scale = .032*(.48**d)
        scale *= (4.6 if planar else 1.)*(4.6 if other else 1.)
        f.add(84,relation(g,p,q),s*t,scale)
