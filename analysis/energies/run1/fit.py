import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from field import fit

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as d:
        m=fit(d['z'].reshape(-1),d['R'].astype(float),d['E'].astype(float).reshape(-1))
    np.savez(sys.argv[2],**m)
