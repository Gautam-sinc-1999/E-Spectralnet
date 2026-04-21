import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, TensorDataset
from sklearn.neighbors import kneighbors_graph
from tqdm import trange
from spectralnet._utils import *
from ._trainer import Trainer
from .._losses import SpectralNetLoss
from .._models import SpectralNetModel
import math
from scipy.spatial import distance
from sklearn.cluster import KMeans
import numpy as np
import random
import faiss

class SpectralTrainer:
    def __init__(self, config: dict, device: torch.device, is_sparse: bool = False):
        """
        Initialize the SpectralNet model trainer.

        Parameters
        ----------
        config : dict
            The configuration dictionary.
        device : torch.device
            The device to use for training.
        is_sparse : bool, optional
            Whether the graph-laplacian obtained from a mini-batch is sparse or not.
            If True, the batch is constructed by taking 1/5 of the original random batch
            and adding 4 of its nearest neighbors to each sample. Defaults to False.

        Notes
        -----
        This class is responsible for training the SpectralNet model.
        The configuration dictionary (`config`) contains various settings for training.
        The device (`device`) specifies the device (CPU or GPU) to be used for training.
        The `is_sparse` flag is used to determine the construction of the batch when the graph-laplacian is sparse.
        """

        self.device = device
        self.is_sparse = is_sparse
        self.spectral_config = config
        self.lr = self.spectral_config["lr"]
        self.n_nbg = self.spectral_config["n_nbg"]
        self.min_lr = self.spectral_config["min_lr"]
        self.epochs = self.spectral_config["epochs"]
        self.scale_k = self.spectral_config["scale_k"]
        self.lr_decay = self.spectral_config["lr_decay"]
        self.patience = self.spectral_config["patience"]
        self.architecture = self.spectral_config["hiddens"]
        self.batch_size = self.spectral_config["batch_size"]
        self.is_local_scale = self.spectral_config["is_local_scale"]
        self.file_name = self.spectral_config['filename'].split('.')[0]

    
    def train(self, X: torch.Tensor, y: torch.Tensor, siamese_net: nn.Module = None) -> SpectralNetModel:
        """
        Train the SpectralNet model.

        Parameters
        ----------
        X : torch.Tensor
            The dataset to train on.
        y : torch.Tensor, optional
            The labels of the dataset in case there are any.
        siamese_net : nn.Module, optional
            The siamese network to use for computing the affinity matrix.

        Returns
        -------
        SpectralNetModel
            The trained SpectralNet model.

        Notes
        -----
        This function trains the SpectralNet model using the provided dataset (`X`) and labels (`y`).
        If labels are not provided (`y` is None), unsupervised training is performed.
        The siamese network (`siamese_net`) is an optional parameter used for computing the affinity matrix.
        The trained SpectralNet model is returned as the output.
        """

        self.X = X.view(X.size(0), -1)

        X_np = self.X.detach().cpu().numpy()

        self.y = y
        self.counter = 0
        self.siamese_net = siamese_net
        self.criterion = SpectralNetLoss()
        self.spectral_net = SpectralNetModel(
            self.architecture, input_dim=self.X.shape[1]
        ).to(self.device)

        self.optimizer = optim.Adam(self.spectral_net.parameters(), lr=self.lr)

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=self.lr_decay, patience=self.patience
        )

        print(self.file_name)
        print("using device",self.device)

        
        #########
        N, f = X_np.shape
        kP = math.ceil(N**0.5)
        # X_sub = []
        # for i in range(15):
        #   indice = np.random.choice(len(X_np), size=kP, replace=False)
        #   X_subt = X_np[indice]

        #   X_sub.extend(X_subt)

        # X_sub = np.array(X_sub)
        # Deterministic distance-based sampling
        # Deterministic distance-based sampling
        X_sub = []

        num_dims = min(15, X_np.shape[1])  # in case features < 15

        for dim in range(num_dims):

            # 1D projection
            x_d = X_np[:, dim]

            # Compute mean of this dimension
            mean_d = np.mean(x_d)

            # Distance from mean (absolute distance)
            distances = np.abs(x_d - mean_d)

            # Average distance in this dimension
            avg_distance = np.mean(distances)

            # Select points whose distance > average
            selected_indices = np.where(distances > avg_distance)[0]

            if len(selected_indices) > kP:
                top_indices = selected_indices[:kP]
            else :
                top_indices = selected_indices

            # Collect selected samples
            X_sub.append(X_np[top_indices])

        X_sub = np.vstack(X_sub)
        X_sub = np.unique(X_sub, axis=0)

        X_sub = np.array(X_sub)

        def faiss_random_walk_with_restart(X_np: np.ndarray,s: int,k: int = 10,walk_length: int = 20,restart_prob: float = 0.15,
                                        ef_search: int = 50,random_state: int = None):
            """
            X_np        : (N, d) dataset (rows = data points)
            s           : number of sampled points
            k           : neighbors per FAISS query
            walk_length : steps per random walk
            restart_prob: restart probability
            ef_search   : HNSW search quality (higher = better, slower)
            """

            if random_state is not None:
                np.random.seed(random_state)
                random.seed(random_state)

            N, d = X_np.shape
            assert s <= N, "s must be <= number of data points"

            # -------- 1. Build FAISS HNSW index --------
            X = X_np.astype(np.float32)
            index = faiss.IndexHNSWFlat(d, 32)  # 32 = graph connectivity
            index.hnsw.efSearch = ef_search
            index.add(X)

            # -------- 2. Random Walk with Restart --------
            sampled = set()
            nodes = list(range(N))

            while len(sampled) < s:
                start = random.choice(nodes)
                current = start

                for _ in range(walk_length):
                    sampled.add(current)
                    if len(sampled) >= s:
                        break

                    if random.random() < restart_prob:
                        current = start
                    else:
                        _, neighbors = index.search(X[current].reshape(1, -1), k + 1)
                        neigh = neighbors[0][1:]  # skip self

                        if len(neigh) == 0:
                            break

                        current = int(random.choice(neigh))

            sampled_indices = list(sampled)[:s]
            X_sampled = X_np[sampled_indices]

            return X_sampled, sampled_indices

        sample = []
        for i in range(5):
            sample_X, indices = faiss_random_walk_with_restart(X_sub,kP)
            sample.extend(sample_X)

        sample = np.array(sample)

##########################

        rep_indices = torch.tensor(sample, dtype=torch.float32)

        train_loader, ortho_loader, valid_loader = self._get_data_loader(rep_indices)

        print("Training SpectralNet:")
        t = trange(self.epochs, leave=True)
        for epoch in t:
            train_loss = 0.0
            for (X_grad, _), (X_orth, _) in zip(train_loader, ortho_loader):
                X_grad = X_grad.to(device=self.device)
                X_grad = X_grad.view(X_grad.size(0), -1)
                X_orth = X_orth.to(device=self.device)
                X_orth = X_orth.view(X_orth.size(0), -1)

                if self.is_sparse:
                    X_grad = make_batch_for_sparse_grapsh(X_grad)
                    X_orth = make_batch_for_sparse_grapsh(X_orth)

                # Orthogonalization step
                self.spectral_net.eval()
                self.spectral_net(X_orth, should_update_orth_weights=True)

                # Gradient step
                self.spectral_net.train()
                self.optimizer.zero_grad()

                Y = self.spectral_net(X_grad, should_update_orth_weights=False)
                if self.siamese_net is not None:
                    with torch.no_grad():
                        X_grad = self.siamese_net.forward_once(X_grad)

                W = self._get_affinity_matrix(X_grad)

                loss = self.criterion(W, Y)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validation step
            valid_loss = self.validate(valid_loader)
            self.scheduler.step(valid_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]
            if current_lr <= self.spectral_config["min_lr"]:
                break
            t.set_description(
                "Train Loss: {:.7f}, Valid Loss: {:.7f}, LR: {:.6f}".format(
                    train_loss, valid_loss, current_lr
                )
            )
            t.refresh()
        
        # torch.save(self.spectral_net.state_dict(), save_mod)
        # print(f"Saved spectral weights to {save_mod}")
        return self.spectral_net

    def validate(self, valid_loader: DataLoader) -> float:
        valid_loss = 0.0
        self.spectral_net.eval()
        with torch.no_grad():
            for batch in valid_loader:
                X, y = batch
                X, y = X.to(self.device), y.to(self.device)

                # X = X.view(X.size(0), -1)

                if self.is_sparse:
                    X = make_batch_for_sparse_grapsh(X)

                Y = self.spectral_net(X, should_update_orth_weights=False)
                with torch.no_grad():
                    if self.siamese_net is not None:
                        X = self.siamese_net.forward_once(X)

                W = self._get_affinity_matrix(X)

                loss = self.criterion(W, Y)
                valid_loss += loss.item()

        valid_loss /= len(valid_loader)
        return valid_loss

    def _get_affinity_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """
        This function computes the affinity matrix W using the Gaussian kernel.

        Args:
            X (torch.Tensor):   The input data

        Returns:
            torch.Tensor: The affinity matrix W
        """

        is_local = self.is_local_scale
        n_neighbors = self.n_nbg
        scale_k = self.scale_k
        Dx = torch.cdist(X, X)
        Dis, indices = get_nearest_neighbors(X, k=n_neighbors + 1)
        scale = compute_scale(Dis, k=scale_k, is_local=is_local)
        W = get_gaussian_kernel(
            Dx, scale, indices, device=self.device, is_local=is_local
        )
        return W

    def _get_data_loader(self, R_) -> tuple:
        """
        This function returns the data loaders for training, validation and testing.

        Returns:
            tuple:  The data loaders
        """
        X_subset = R_

        if self.y is None:
            y_subset = torch.zeros(len(X_subset))
        else:
            y_subset = self.y[R_]

        train_size = int(0.9 * len(X_subset))
        valid_size = len(X_subset) - train_size

        dataset = TensorDataset(X_subset, y_subset)
        train_dataset, valid_dataset = random_split(dataset, [train_size, valid_size])

        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        ortho_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        valid_loader = DataLoader(
            valid_dataset, batch_size=self.batch_size, shuffle=False
        )

        return train_loader, ortho_loader, valid_loader