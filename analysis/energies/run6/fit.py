import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import sys
import numpy as np
from field import fit

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as f:
        model=fit(f['z'].astype(np.uint8),f['R'].astype(float),f['E'].astype(float).reshape(-1))
    np.savez(sys.argv[2],**model)
