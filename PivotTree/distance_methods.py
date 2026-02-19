import numpy as np
from sklearn.metrics import pairwise_distances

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















