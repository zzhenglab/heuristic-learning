import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import sys
import numpy as np
from field import predict

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as f, np.load(sys.argv[2],allow_pickle=False) as q:
        assert np.array_equal(f['z'],q['z'])
        E,F=predict(f,q['R'].astype(float))
    np.savez(sys.argv[3],E=E,F=F)
