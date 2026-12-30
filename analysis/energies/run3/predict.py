import sys
from energy import predict
import numpy as np

def main(model, query, output):
    with np.load(model, allow_pickle=False) as params:
        with np.load(query, allow_pickle=False) as data:
            result = predict(data['z'], data['R'].astype(float), params)
    np.savez(output, **result)

if __name__ == "__main__":
    main(*sys.argv[1:])
