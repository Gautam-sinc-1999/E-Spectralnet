import torch
import numpy as np
import sys
import os
import pandas as pd
import csv
import time
import psutil
import math

from data import load_data
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from spectralnet import SpectralNet

from sklearn.metrics import normalized_mutual_info_score as nmi
from scipy.optimize import linear_sum_assignment


def nmi_score(cluster_assignments, y):
    # Convert PyTorch tensors to numpy if needed
    if hasattr(cluster_assignments, "cpu"):
        cluster_assignments = cluster_assignments.cpu().numpy()
    else:
        cluster_assignments = np.array(cluster_assignments)

    if hasattr(y, "cpu"):
        y = y.cpu().numpy()
    else:
        y = np.array(y)

    return nmi(cluster_assignments, y)


def clustering_accuracy(y_true, y_pred):
    """
    Calculate clustering accuracy using the Hungarian algorithm.
    GPU-safe version.
    """

    # Convert from GPU tensors to numpy arrays
    if hasattr(y_true, "cpu"):
        y_true = y_true.cpu().numpy()
    else:
        y_true = np.array(y_true)

    if hasattr(y_pred, "cpu"):
        y_pred = y_pred.cpu().numpy()
    else:
        y_pred = np.array(y_pred)

    assert y_pred.size == y_true.size

    labels = np.unique(y_true)
    clusters = np.unique(y_pred)

    cost_matrix = np.zeros((len(labels), len(clusters)), dtype=np.int64)

    for i, label in enumerate(labels):
        for j, cluster in enumerate(clusters):
            cost_matrix[i, j] = np.sum((y_true == label) & (y_pred == cluster))

    # Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)

    acc = cost_matrix[row_ind, col_ind].sum() / len(y_true)
    return acc


def data(file_name, i):

    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    x, y, k = load_data(file_name)
    N, f = x.shape
    X = torch.Tensor(x).to(device)
    print(X.device)

    if y is not None:
        y = torch.Tensor(y).to(device)
    else:
        y = None

    ae_batch = 256
    siamese_batch = 128
    spectral_batch = 1024

    spectralnet = SpectralNet(
        n_clusters=k,
        should_use_pp=True,
        should_use_ae=True,
        should_use_siamese=True,
        ae_hiddens = [512, 512, 2048, k],
        siamese_hiddens = [1024, 1024, 512, k],
        spectral_hiddens = [1024, 1024, 512, k],
        filename = file_name,
        ae_batch_size = ae_batch,
        siamese_batch_size = siamese_batch,
        spectral_batch_size = spectral_batch,
    )
    spectralnet.fit(X)
    cluster_assignments = spectralnet.predict(X, batch_size=256)
    # embeddings = spectralnet.embededings_

    # Track runtime
    end_time = time.time()
    runtime = end_time - start_time

     # Memory usage (CPU)
    process = psutil.Process(os.getpid())
    memory_used = process.memory_info().rss / (1024 * 1024)  # MB


    clustering_acc, nmi_s = None, None
    if y is not None:
        clustering_acc = clustering_accuracy(y , cluster_assignments)
        nmi_s = nmi_score(cluster_assignments, y)
        print(f"NMI: {np.round(nmi_s, 3)}")
        print(f"Clustering Acc: {np.round(clustering_acc, 3)}")

        result_mat = dict()
        result_mat['filename'] = file_name
        result_mat['Cluster_k'] = k
        result_mat['ae_batch'] = ae_batch
        result_mat['spectral_batch'] = spectral_batch
        result_mat['siamese_batch'] = siamese_batch
        result_mat['N (shape[0])'] = N
        result_mat['f [shape[1]]'] = f
        result_mat['Clustering Accuracy'] = np.round(clustering_acc,3)
        result_mat['NMI SCore'] = np.round(nmi_s,3)
        result_mat['Runtime (s)'] = np.round(runtime,3)
     
        

        res = pd.DataFrame([result_mat])
        csv_file = "SPECTRALNET_SYN.csv"
        if os.path.exists(csv_file):
            res.to_csv(csv_file, mode='a', header=False, index=False)
        else:
            res.to_csv(csv_file, mode='w', header=True, index=False)

    print(f"{file_name}, results has been succesfully saved")


folder_path = '../Data'


# Optional: File extensions to include (e.g., .csv, .tsv, .txt)
allowed_extensions = ('.csv','.txt')

# Get all files with allowed extensions
file_list = [f for f in os.listdir(folder_path) if f.endswith(allowed_extensions)]

# Check if files found
if not file_list:
    print("No files found in the directory.")
else:
    print(f"Found {len(file_list)} files.")

# Loop over files
for file_name in file_list:
    file_path = os.path.join(folder_path, file_name)
    print(f"\nProcessing: {file_name}")
    for i in range(20):
        try:
            data(file_name, i)
        except Exception as e:
            print("Error :",e)
        
print("done for the synthetic")