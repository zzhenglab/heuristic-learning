import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
import field

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as x:
        m=field.train(x['z'],np.asarray(x['R'],float),np.asarray(x['E'],float).reshape(-1))
    if sum(v.nbytes for v in m.values())>16384:
        raise ValueError("Model too large")
    np.savez(sys.argv[2],**m)
