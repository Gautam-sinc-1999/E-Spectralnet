import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np

from data_mnist import load_data

from spectralnet2 import Metrics
from spectralnet2 import SpectralNet
import os
import pandas as pd

def main():
    x_train, x_test, y_train, y_test = load_data("mnist")

    X = torch.cat([x_train, x_test])

    if y_train is not None:
        y = torch.cat([y_train, y_test])
    else:
        y = None

    spectralnet = SpectralNet(
        n_clusters=10,
        should_use_pp=True,
        should_use_ae=True,
        should_use_siamese=True,
    )
    spectralnet.fit(X, y)
    cluster_assignments = spectralnet.predict(X)
    embeddings = spectralnet.embeddings_

    if y is not None:
        y = y.detach().cpu().numpy()
        acc_score = Metrics.acc_score(cluster_assignments, y, n_clusters=10)
        nmi_score = Metrics.nmi_score(cluster_assignments, y)
        print(f"ACC: {np.round(acc_score, 3)}")
        print(f"NMI: {np.round(nmi_score, 3)}")

        result_mat = dict()
        # result_mat['Number'] =
        result_mat['Clustering Accuracy'] = np.round(acc_score, 3)
        result_mat['NMI SCore'] = np.round(nmi_score, 3)
     
        res = pd.DataFrame([result_mat])
        csv_file = "SPECTRALNET_SYN.csv"
        if os.path.exists(csv_file):
            res.to_csv(csv_file, mode='a', header=False, index=False)
        else:
            res.to_csv(csv_file, mode='w', header=True, index=False)
        

    return embeddings, cluster_assignments


if __name__ == "__main__":
    # for i in range(20) :
    embeddings, assignments = main()
