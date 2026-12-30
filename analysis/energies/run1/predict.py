import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from field import predict

if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as m, np.load(sys.argv[2],allow_pickle=False) as q:
        e,f=predict(q['z'].reshape(-1),q['R'].astype(float),**m)
    np.savez(sys.argv[3],E=e,F=f)
