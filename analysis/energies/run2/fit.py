import os, sys
for key in ('OMP','MKL','OPENBLAS','BLIS','NUMEXPR'):
    os.environ[key+'_NUM_THREADS'] = '1'
import numpy as np
import core

if __name__ == '__main__':
    with np.load(sys.argv[1],allow_pickle=False) as d:
        model = core.train(d['z'],d['R'],d['E'])
    np.savez(sys.argv[2],**model)
