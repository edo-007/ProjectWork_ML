import numpy as np
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel
from sklearn.cluster import MiniBatchKMeans

from abc import ABC, abstractmethod

class AbstractPairwiseDistance(ABC):
    @abstractmethod
    def __getitem__(self, key) -> np.ndarray:
        pass
        

class NaivePairwiseDistance(AbstractPairwiseDistance):

    def __init__(self, X, metric='euclidean'):
        self.distance_matrix = pairwise_distances(X, metric=metric)
        self.shape = (X.shape[0], X.shape[0])  # Per sembrare una matrice NxN

    def __getitem__(self, key):
        rows, cols = key
        return self.distance_matrix[np.ix_(rows, cols)]

class LazyPairwiseDistance(AbstractPairwiseDistance):

    def __init__(self, X, metric='euclidean', track_usage=True):
        """
        :param X: Dataset input (N_samples, N_features)
        :param metric: Metrica di distanza (es. 'euclidean', 'cosine')
        :param track_usage: Se True, mantiene in memoria una matrice booleana NxN 
                            degli indici calcolati. Utile per debug, costoso per RAM.
        """
        self.X = X
        self.shape = (X.shape[0], X.shape[0])
        self.metric = metric
        self.track_usage = track_usage

        # Inizializzazione condizionale della maschera
        if self.track_usage:
            self.visited_mask = np.zeros(self.shape, dtype=bool)
        else:
            self.visited_mask = None

    def __getitem__(self, key):
        rows, cols = key

        subset_A = self.X[rows] 
        subset_B = self.X[cols]

        # Gestione vettori 1D -> 2D (es. input singolo intero)
        if subset_A.ndim == 1: subset_A = subset_A.reshape(1, -1)
        if subset_B.ndim == 1: subset_B = subset_B.reshape(1, -1)

        #  Aggiornamento maschera (se tracking attivo)
        if self.track_usage:
            self._update_visited_mask(rows, cols)

        return pairwise_distances(subset_A, subset_B, metric=self.metric)

    def _update_visited_mask(self, rows, cols):
        """Helper interno per aggiornare la maschera booleana."""
        
        # Check per capire se stiamo usando liste/array (Fancy Indexing) o slice/int
        is_r_seq = not isinstance(rows, (int, np.integer, slice))
        is_c_seq = not isinstance(cols, (int, np.integer, slice))

        if is_r_seq and is_c_seq:
            # Caso "Fancy Indexing Puro"-> Serve np.ix_
            try:
                r_arr = np.asanyarray(rows).flatten()
                c_arr = np.asanyarray(cols).flatten()
                self.visited_mask[np.ix_(r_arr, c_arr)] = True
            except Exception as e:
                print(f"Warning mask update: {e}")
        else: # Tutti gli altri casi (Slice-Slice, Int-Int, Misto Slice-Lista)
            # broadcasting gestito automaticamente da numpy
            try:
                self.visited_mask[rows, cols] = True
            except IndexError:
                 print(f"Warning: Indici fuori range nel tracking. Shape: {self.shape}")

    # Metodo utility per vedere quanto abbiamo calcolato
    def get_usage_stats(self):
        if not self.track_usage:
            return "Tracking disabilitato."
        
        visited_count = np.sum(self.visited_mask)
        total_count = self.shape[0] * self.shape[1]
        return f"Celle visitate: {visited_count}/{total_count} ({visited_count/total_count:.2%})"
        
        
class NystromLazySimilarity(AbstractPairwiseDistance):
    def __init__(self, X, n_components=50, selector='random', gamma=None, kernel='rbf', random_state=None):
        """
        Approssimazione di Nystrom per il calcolo lazy della matrice delle similarità (Kernel).
        Matrice approssimata K ~ C * W^-1 * C.T
        Dove:
          - C = K(X_subset, Landmarks)
          - W = K(Landmarks, Landmarks)
        
        :param X: Dataset (N, D)
        :param n_components: Numero di landmarks da campionare
        :param gamma: Parametro gamma per RBF (se None, default sklearn)
        :param kernel: Tipo di kernel ('rbf', 'linear')
        :param random_state: Seed per riproducibilità
        """
        self.X = X
        self.shape = (X.shape[0], X.shape[0])
        self.selector = selector
        self.gamma = gamma
        self.kernel = kernel

        self.n_components = min(n_components, X.shape[0])
        if n_components > X.shape[0]:
            print("Warning: n_components > #rows di X")
        
        self.landmarks = self._select_landmarks(self.selector, random_state=random_state) # Selezione casuale dei Lndmks
        
        # Calcolo W = K[Lndmks, Lndmks]
        self.W = self._compute_kernel(self.landmarks, self.landmarks)
        
        # Calcolo pseudo-inversa di W per proiezione
        # Usa pinv per stabilità numerica (W potrebbe essere singolare)
        self.W_inv = np.linalg.pinv(self.W)

    def get_embeddings(self):
        # Calcoliamo C rispetto a tutte le istanze X
        C = self._compute_kernel(self.X, self.landmarks)
        
        # Decomposizione di W 
        evalues, evects = np.linalg.eigh(self.W)
        
        # Pulizia per stabilità numerica
        mask = evalues > 1e-12
        evalues = evalues[mask]
        U = evects[:, mask]
        
        # Calcolo Lambda^(-1/2) 
        _Lambda_inv_sqrt = np.diag(1.0 / np.sqrt(evalues))
        
        # 5. Calcoliamo Z = C * U * Lambda^(-1/2)
        Z = C @ U @ _Lambda_inv_sqrt
        
        return Z 

    def _select_landmarks(self, selector, random_state):

        N = self.X.shape[0]
        rng = np.random.default_rng(random_state)

        if selector == "random":
            # --- Random Point Sampling  ---
            landmark_idx = rng.choice(X.shape[0], 
                size=self.n_components, 
                replace=False
            )

        elif selector == "farthest_point":
            # --- Farthest Point Sampling ---
            # https://medium.com/@konyakinsergey/farthest-point-sampling-for-k-means-clustering-23a6dfc2dfb1
            
            # Lista per salvare i landmarks (centroidi) scelti (scelgo il primo landmark in modo casuale)
            landmark_idx = np.empty(self.n_components, dtype=int)
            landmark_idx[0] = rng.choice(N)

            # Lista per tracciare la distanza minima di ogni punto dal landmark più vicino
            min_distances = np.full(N, np.inf)
            
            for i in range(1, self.n_components):

                # 1. For a data point, find the Euclidean distances between that data point and every other centroid
                last_added = self.X[landmark_idx[i-1]]
                dist_to_last = np.sum((self.X - last_added)**2, axis=1)
                
                # 2. Save the minimum distance (the distance between a data point and its closest existing centroid) in a list
                min_distances = np.minimum(min_distances, dist_to_last)
                
                # 4. After obtaining a list of minimum distances, find the maximum of these distances. 
                # The data point with the highest minimum distance will be our new centroid
                landmark_idx[i] = np.argmax(min_distances) 
                # WARNING: argmax potrebbe ritornare un valore già scelto (raro).
                # Azzerare le distanze dei landmarks già scleti in modo che non vengano ripescati

        elif selector == "kmeans_instances":
            # --- MiniBatch K-Means Sampling ---
            # Approssimazione K-Medoids tramite MiniBatch K-Means
            # Trova i centri di gravità dei dati, poi prende le istanze (data point) reali più vicine.
            
            kmeans = MiniBatchKMeans(
                n_clusters=self.n_components, 
                random_state=random_state, 
                batch_size=1024,
                n_init="auto"
            )
            kmeans.fit(self.X)
            
            # Trova l'indice dell'istanza reale più vicina a ciascun centroide astratto
            landmark_idx = pairwise_distances_argmin(kmeans.cluster_centers_, self.X)
            # Rimuovi duplicati 
            landmark_idx = np.unique(landmark_idx)
            # compensa con random (se non ho trovato abbastanza landmarks)
            if len(landmark_idx) < self.n_components:

                available_idx = np.setdiff1d(np.arange(N), landmark_idx)
                new_idx = rng.choice(available_idx, 
                                size=self.n_components - len(landmark_idx),
                                replace=False
                        )
                landmark_idx = np.concatenate([landmark_idx, new_idx])
                

        else: raise ValueError(f"Kernel {self.kernel} non supportato in questa classe.")

        return self.X[landmark_idx]



    def _compute_kernel(self, A, B):
        """Wrapper per calcolare il kernel richiesto."""
        if self.kernel == 'rbf':
            return rbf_kernel(A, B, gamma=self.gamma)
        elif self.kernel == 'linear':
            return linear_kernel(A, B)
        else:
            raise ValueError(f"Kernel {self.kernel} non supportato in questa classe.")

    def __getitem__(self, key):
        rows, cols = key
        
        subset_A = self.X[rows]
        subset_B = self.X[cols]
        
        # Gestione input 1D
        if subset_A.ndim == 1: subset_A = subset_A.reshape(1, -1)
        if subset_B.ndim == 1: subset_B = subset_B.reshape(1, -1)
        
        # Nystrom Formula: K_approx(A, B) = K(A, L) * W^-1 * K(B, L)^T
        
        # C_rows = K(subset_A, landmarks)
        C_rows = self._compute_kernel(subset_A, self.landmarks)
        
        # C_cols = K(subset_B, landmarks)
        # Nota: in realtà servirebbe K(landmarks, subset_B) se seguissimo A * W^-1 * B, 
        # ma dato che il kernel è simmetrico K(B, L) = K(L, B).T
        # Nella formula finale: C_rows (N_A x m) @ W_inv (m x m) @ C_cols.T (m x N_B) -> (N_A x N_B)
        C_cols = self._compute_kernel(subset_B, self.landmarks)
        
        return (C_rows @ self.W_inv) @ C_cols.T

        

############################### Benchmarking ######################################################################

import tracemalloc

def measure_memory(cls_factory, label):
    tracemalloc.start()
    
    snapshot1 = tracemalloc.take_snapshot()
    obj = cls_factory() # Creazione dell'oggetto
    snapshot2 = tracemalloc.take_snapshot()
    
    # Calcolo differenza
    current, peak = tracemalloc.get_traced_memory()
    stats = snapshot2.compare_to(snapshot1, 'lineno')
    
    # Somma totale della memoria allocata specificamente da questa operazione
    diff_size = sum(stat.size_diff for stat in stats)
    
    print(f"[{label}]")
    print(f"   Memoria allocata dall'oggetto: {diff_size / 1024 / 1024:.2f} MB")
    print(f"   Picco di memoria raggiunto:    {peak / 1024 / 1024:.2f} MB")
    print("-" * 40)
    
    tracemalloc.stop()
    return obj


if __name__ == "__main__":
    
    N_SAMPLES, N_FEATURES = 10000, 10

    print(f"Generazione dati: {N_SAMPLES} campioni...")
    X = np.random.rand(N_SAMPLES, N_FEATURES)
    
    print("\n--- INIZIO BENCHMARK MEMORIA ---\n")

    # Test Naive (Dovrebbe esplodere a ~800MB)
    try: 
        measure_memory(lambda: NaivePairwiseDistance(X), "NAIVE Approach")
    except MemoryError:
        print("[NAIVE] Errore: Memoria insufficiente per allocare la matrice!")

    # Test Lazy senza Tracking (Dovrebbe essere quasi 0 MB)
    measure_memory(lambda: LazyPairwiseDistance(X, track_usage=False), "LAZY (No Track)")

    # Test Lazy con Tracking (Dovrebbe occupare circa 100MB)
    # 10,000 * 10,000 * 1 byte (bool) = 100 MB
    measure_memory(lambda: LazyPairwiseDistance(X, track_usage=True), "LAZY (With Track)")

    # Test Nystrom (Dovrebbe occupare poco: ~ m^2 + m*features)
    measure_memory(lambda: NystromLazySimilarity(X, n_components=100), "NYSTROM Approx")
















