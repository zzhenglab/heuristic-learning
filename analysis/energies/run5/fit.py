import os
for k in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['VECLIB_MAXIMUM_THREADS']='1'
import sys
import numpy as np
from field import fit

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as d:
        model=fit(d['z'],d['R'],d['E'])
    np.savez(sys.argv[2],**model)
