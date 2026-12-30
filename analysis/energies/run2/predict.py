import os, sys
for key in ('OMP','MKL','OPENBLAS','BLIS','NUMEXPR'):
    os.environ[key+'_NUM_THREADS'] = '1'
import numpy as np
import core

if __name__ == '__main__':
    with np.load(sys.argv[1],allow_pickle=False) as saved:
        model = dict(saved)
    with np.load(sys.argv[2],allow_pickle=False) as query:
        E = core.predict(model,query['R'])
    if not np.isfinite(E).all():
        raise ArithmeticError('Nonfinite output')
    np.savez(sys.argv[3],E=E)
