import sys
from energy import fit
import numpy as np

def main(train, model):
    with np.load(train, allow_pickle=False) as data:
        params = fit(data['z'], data['R'].astype(float), data['E'].astype(float))
    np.savez(model, **params)

if __name__ == "__main__":
    main(*sys.argv[1:])
