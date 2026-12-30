import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
import field

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as m, np.load(sys.argv[2],allow_pickle=False) as x:
        y=field.predict(x['z'],np.asarray(x['R'],float),m)
    np.savez(sys.argv[3],**y)
