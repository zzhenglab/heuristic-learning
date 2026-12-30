from math import erfc
import numpy as np

def tendency(role, name):
    s = str(name)
    if role in ("electrophile", "halide", "aryl_halide"):
        if "Br" in s or "I" in s or "bromo" in s.lower() or "iodo" in s.lower():
            return 1.
        if "S(" in s and s.count("O") >= 2:
            return 0.
        if "Cl" in s or "chloro" in s.lower():
            return -1.
    if role in ("nucleophile", "boronate", "organoboron"):
        if "B(O)O" in s or "OB(O)" in s or "boronic acid" in s.lower():
            return .8
        if "[B-" in s and s.count("F") >= 2:
            return -.6
    return 0.

def attributes(label):
    import re
    s=str(label)

    symbols=re.findall(r'Cl|Br|Li|Na|Cs|Si|Fe|[BCNOPSIFK]|[cnos]',s)
    n=max(1,len(symbols))
    counts=lambda chars:sum(x in chars for x in symbols)
    carb=counts({'C','c'})
    h=counts({'F','I','Cl','Br'})
    return np.array([np.log1p(n),np.log1p(carb),s.count('.')+1,
                     counts({'O','o'})/n, counts({'n','N'})/n, counts({'P'})/n,
                     h/n,counts({'K','Na','Li','Cs'})/n,counts({'Fe'})/n,
                     s.count('-')/n,s.count('+')/n,
                     (s.count('=')+.5*counts({'c','n','o','s'}))/n,
                     (s.count('(')+s.count(')'))/(2*n),s.count('#')/n,
                     sum(c.isdigit() for c in s)/n,
                     max((s.count(key) for key in ('C(C)(C)','C(C)C')),default=0)/n,
                     float('B(O)O' in s),float('Br' in s),float('Cl' in s),float('I' in s)])

def similarity(labels, early):
    z = np.stack([attributes(name) for name in labels])

    if early:
        z = z[:, 3:9]
    z = z[:, np.ptp(z, axis=0) > 1.e-10]
    if not z.size:
        return np.eye(len(labels))
    z = (z-z.mean(0))/np.maximum(z.std(0), 1.e-9)
    return np.exp(-np.sqrt(np.square(z[:,None]-z[None]).mean(axis=2)))

def choose(options, history, seed, unavailable=()):

    keys = sorted(options)
    values = [sorted(set(options[k])) for k in keys]
    size = np.array([len(v) for v in values])
    t = len(history)
    if any(size == 0) or not keys or t >= np.prod(size):
        raise ValueError("No available condition")
    grid = np.indices(tuple(size), dtype=np.int32).reshape(len(keys), -1)
    allow=np.ones(grid.shape[1],bool)
    for c in unavailable:
        idx=tuple(v.index(c[k]) for v,k in zip(values,keys))
        allow[np.ravel_multi_index(idx,size)]=False
    if t>=allow.sum(): raise ValueError("No legal choice remains")
    rng = np.random.Generator(np.random.PCG64([seed, t]))
    if t == 0:
        win = np.flatnonzero(allow)[rng.integers(allow.sum())]
    else:
        obs = np.array([[v.index(p[k]) for k,v in zip(keys,values)] for p,_ in history])
        used = np.ravel_multi_index(obs.T, size)
        y = np.array([v for _,v in history], float)
        z = np.log(35./np.maximum(1.5, 101.5-y))
        z = (z-z.mean())/max(z.std(), .15)
        weights = (1./size)/(1./size).mean()
        prior = np.zeros(grid.shape[1])
        late = t >= 8
        density = np.zeros_like(prior)
        K = np.zeros((t, len(prior)))
        for k,levels,w,x,h in zip(keys,values,weights,grid,obs.T):
            role = k.lower().replace("-", "_").replace(" ", "_")
            a = np.array([tendency(role, v) for v in levels])
            prior += .6*(a[x]-a.mean())
            score = (x == h[:,None])
            if role not in ("electrophile","nucleophile","halide","aryl_halide",
                            "boronate","organoboron","amine","substrate"):
                sim = similarity(levels, not late)
                c = np.sqrt((sim**2).mean(axis=0)) if late else sim.mean(axis=0)
                density += ((c-c.mean())/max(1.e-5, c.std()))[x]
                score = .7*score + .3*sim[h[:,None], x]
            K += w*score

        prior += (.04 if late else .15*((t-10)/9.))*density
        K = .25+np.exp(.4*(K-weights.sum()))
        inv = np.linalg.inv(K[:,used]+.06*np.eye(t))
        diff = prior + (inv@(z-prior[used]))@K - z.max()
        sd = np.sqrt(np.maximum(1.e-10, 1.25-np.einsum("ij,ij->j", K, inv@K)))
        q = diff/sd
        cdf = .5*np.fromiter(map(erfc, -q/2**.5), float, len(q))
        score = sd*(np.exp(-.5*q*q)/np.sqrt(2*np.pi)+q*cdf)
        if not allow[used].all(): raise ValueError("Invalid history")
        score[~allow] = -np.inf
        score[used] = -np.inf
        ties = np.flatnonzero(score >= score.max()-1.e-10)
        win = ties[rng.integers(len(ties))]
    return {k:v[int(i)] for k,v,i in zip(keys,values,grid[:,win])}
