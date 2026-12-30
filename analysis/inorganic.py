from collections import Counter, defaultdict
import re

FINAL = 'OHXDVNL'
HALOGENS = frozenset('F Cl Br I'.split())
ADMIT = frozenset('Cu1 Mn2 Mn3 Co2 Ir4'.split())
NOMINAL = {e: v for v, names in (
    (1, 'Li Na K Rb Cs Ag H'), (2, 'Be Mg Ca Sr Ba Co Cu Zn Cd Hg Pb Ni Pd'),
    (3, 'B Al Ga In Sc Y La Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Bi Fe Mn Cr Rh Au Tl'),
    (4, 'Si Ge Sn Ti Zr Hf Ce Ru Ir Pt Os Th U Pu'), (5, 'V Nb Ta P As Sb'),
    (6, 'S Se Te Mo W'), (7, 'Re'), (-1, 'F Cl Br I'), (-2, 'O'), (-3, 'N')
) for e in names.split()}

def elements(q):
    return frozenset(re.findall('[A-Z][a-z]?', q))

def amounts(q):

    stack, end = [Counter()], 0
    for match in re.finditer(r'([A-Z][a-z]?|[()])(\d+(?:\.\d+)?|\.\d+)?', q):
        if match.start() != end:
            raise ValueError('formula syntax')
        end = match.end()
        e, n = match.groups()
        n = float(n or 1)
        if e == '(':
            stack.append(Counter())
        elif e == ')':
            part = stack.pop()
            for atom, x in part.items():
                stack[-1][atom] += x*n
        else:
            stack[-1][e] += n
    if len(stack) != 1 or end != len(q):
        raise ValueError('formula syntax')
    return stack[0]

def charges(q):

    a = amounts(q)
    if a.keys() - NOMINAL.keys():
        return {}
    balance = sum(a[x]*NOMINAL[x] for x in sorted(a))
    result = {}
    for e in sorted(a):
        if a[e] > 0:
            v = NOMINAL[e] - balance/a[e]
            if 1 <= round(v) <= 6 and abs(v-round(v)) <= 0.25:
                result[e] = e + str(round(v))
    return result

def ranking(c):
    return sorted(c, key=lambda x: (-c[x], x))

def compatible(val, admit):
    choices = {}
    for key, c in val.items():
        if (admit is not None and key not in admit) or sum(c.values()) < 10:
            continue
        e = key[:-1]
        for p in ranking(c):
            if elements(p) == {e, 'O'}:
                a = amounts(p)
                if 2*a['O'] == int(key[-1])*a[e] and 5*c[p] >= 4*max(c.values()):
                    choices[key] = p
                    break
    return choices

def fit(train, flags=FINAL, admit=ADMIT):

    prior, ox, salt, donor, val = (defaultdict(Counter) for _ in range(5))
    for q, answers in train.items():
        t = elements(q)
        s = str(int('O' in t))
        keys = charges(q) if 'V' in flags and 'O' in t else {}
        for route in answers:
            for p in route:
                ep = elements(p)
                if 'H' in flags and len(ep) == 2:
                    for x in sorted(ep & HALOGENS):
                        salt[x+':'+next(iter(ep-{x}))][p] += 1
                for e in sorted((t & ep) - {'O'}):
                    prior[e][p] += 1
                    if e in keys:
                        val[keys[e]][p] += 1
                    if 'O' in flags:
                        ox[s+e][p] += 1
                    if 'X' in flags and e in HALOGENS and 'O' in t:
                        donor[e][p] += 1

    def modes(table):
        return {key: ranking(c)[0] for key, c in table.items()}

    return dict(flags=flags, val=compatible(val, admit), modes=modes(prior),
                ox=modes(ox), salt=modes(salt),
                donors={e: ranking(c) for e, c in donor.items()})

def halide(state, q, t, x, src):
    if 'O' not in t and 'H' in state['flags']:
        chosen = {e: state['salt'][x+':'+e] for e in t-{x} if x+':'+e in state['salt']}
        if chosen:
            src.update(chosen)
            del src[x]
    if 'O' in t and 'X' in state['flags']:
        qty = amounts(q)
        for p in state['donors'].get(x, []):
            metals = elements(p) - {x, 'N', 'H', 'O'}
            if not metals <= t:
                continue
            a = amounts(p)
            left = {e: qty[e]-qty[x]*a[e]/a[x] for e in metals}
            if any(v < -1e-6 for v in left.values()):
                continue
            src[x] = p
            if 'D' in state['flags']:
                for e, v in left.items():
                    if abs(v) < 1e-6:
                        del src[e]
            break

def sources(state, q, t):
    s = str(int('O' in t))
    src = {e: state['ox'].get(s+e, state['modes'][e]) for e in sorted(t-{'O'})}
    if 'V' in state['flags'] and 'O' in t:
        for e, k in charges(q).items():
            if k in state['val']:
                src[e] = state['val'][k]
    if len(t & HALOGENS) == 1:
        halide(state, q, t, next(iter(t & HALOGENS)), src)
    if 'N' in state['flags'] and {'Si', 'O', 'N'} <= t:
        a = amounts(q)
        extra = a['N'] - 4*a['Si']/3
        if abs(extra) < 1e-6:
            src['N'] = 'Si3N4'
            del src['Si']
        elif 'L' in state['flags'] and 0 < extra <= a['Al']+1e-6 and 'Al' in src:
            src['Si'], src['N'] = 'Si3N4', 'AlN'
            if abs(extra-a['Al']) < 1e-6:
                del src['Al']
    return src

def predict(state, q):

    return sorted(set(sources(state, q, elements(q)).values()))
