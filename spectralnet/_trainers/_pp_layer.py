
import numpy as np
import pandas as pd
import math
import random

class PP_LAYER:
    def __init__(self, X):
        if hasattr(X, "cpu"):  # torch tensor
            X = X.detach().cpu().numpy()
        self.X_np = X

    def process(self):
        N, f = self.X_np.shape
        kP = math.ceil(N**0.5)
        X_sub = []
        print("N = ",N)
        available_indices = np.arange(N)
        selected_global_indices = set()

        for i in range(15):
            remaining = np.array(list(set(available_indices) - selected_global_indices))

            if len(remaining) < kP:
                break  # or handle last batch separately

            indice = np.random.choice(remaining, size=kP, replace=False)

            X_subt = self.X_np[indice]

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
                X_sub.append(self.X_np[idx])

        X_sub = np.array(X_sub)
        X_sub = np.unique(X_sub, axis=0)

        print("Points selected = ",len(X_sub))

        return X_sub
