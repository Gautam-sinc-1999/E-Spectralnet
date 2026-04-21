import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
import random

import os
import torch
import torch.nn as nn
import torch.optim as optim


from ._trainer import Trainer

from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


class PP_LAYER:
    def __init__(self, dataset):
        self._dataset = dataset

    def process(self):
        # Load the ENTIRE dataset into a single numpy array (not just the first sample)
        loader = DataLoader(self._dataset, batch_size=2048, shuffle=False)
        all_x = []
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            all_x.append(x.cpu().numpy())
        X_np = np.concatenate(all_x, axis=0)

        # Flatten images: (N, C, H, W) or (N, H, W) -> (N, features)
        if X_np.ndim > 2:
            X_np = X_np.reshape(X_np.shape[0], -1)

        N, f = X_np.shape
        kP = math.ceil(N**0.5)
        X_sub = []
        print("N = ", N)
        available_indices = np.arange(N)
        selected_global_indices = set()

        for i in range(15):
            remaining = np.array(list(set(available_indices) - selected_global_indices))

            if len(remaining) < kP:
                break  # not enough points left for another round

            indice = np.random.choice(remaining, size=kP, replace=False)

            X_subt = X_np[indice]

            dim = np.random.randint(0, f)
            x = X_subt[:, dim]

            pairwise_dist = np.abs(x[:, None] - x[None, :])
            triu_idx = np.triu_indices(kP, k=1)

            mean_pairwise = pairwise_dist[triu_idx].mean()

            mask = pairwise_dist > mean_pairwise
            mask[np.tril_indices(kP)] = False

            selected_indices = np.unique(np.argwhere(mask).flatten())

            global_selected = indice[selected_indices]

            for idx in global_selected:
                selected_global_indices.add(idx)
                X_sub.append(X_np[idx])

        X_sub = np.array(X_sub)
        X_sub = np.unique(X_sub, axis=0)

        print("Points selected = ", len(X_sub))

        # Return as float32 torch Tensor so _cluster.py can wrap it in _FeatureDataset
        return torch.from_numpy(X_sub.astype(np.float32))
