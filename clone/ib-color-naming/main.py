from xml.parsers.expat import model

import matplotlib.pyplot as plt
from src import ib_naming_model
from src.tools import *
import numpy as np

LOGGER = get_logger('main')

data = np.load(
    r"G:\Rovereto\semantics\pwm_matrices\all_pW_given_M.npz"
)

def main():
    # load model
    model = ib_naming_model.load_model()
    curve = model.IB_curve

    # theoretical bound
    plt.figure()
    plt.plot(curve[0], curve[1])
    plt.xlabel('complexity, $I(M;W)$')
    plt.ylabel('accuracy, $I(W;U)$')
    plt.xlim([0, H(model.pM)])
    plt.ylim([0, model.I_MU + 0.1])

    # generate fake (random) data and fit an optimal IB system
    pW_M_1 = data["lang_3"]
    pW_M_1 /= pW_M_1.sum(axis=1)[:, None]
    print(model.fit(pW_M_1))
    epsilon, gnid, bl, qW_M_fit = model.fit(pW_M_1)
    accuracy = float(model.accuracy(pW_M_1))
    complexity = float(model.complexity(pW_M_1))
    plt.plot(complexity, accuracy, "ro", markersize=5)

    # let's plot a mode map!
    plt.figure(figsize=(6.4, 2.5))
    model.mode_map(pW_M_1)
    plt.title('Observed language system')
    plt.tight_layout()
    print(complexity, accuracy)


    plt.figure(figsize=(6.4, 2.5))
    model.mode_map(qW_M_fit)
    plt.title(f"Best-fit optimal system: β = {bl:.3f}")
    plt.tight_layout()
    plt.show()  


if __name__ == '__main__':
    main()
