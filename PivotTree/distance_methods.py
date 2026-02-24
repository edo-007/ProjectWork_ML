"""
Strategie di calcolo per matrici di distanza/similarità pairwise.

Implementa 3 approcci con la stessa interfaccia (operator [rows, cols]):

  1. NaivePairwiseDistance   – Precalcola l'intera matrice N×N in memoria. 
                               Veloce nelle query, ma O(N²) in MEM.

  2. LazyPairwiseDistance    – Non alloca nulla: calcola le distanze on-demand 
                               ad ogni chiamata di __getitem__. MEM ~0, ma ogni 
                               query è un ricalcolo.

  3. NystromLazySimilarity   – Approssimazione di Nyström della matrice di similarità 
                               (kernel). Seleziona m << N landmarks e usa la formula 
                               K ≈ C · W⁻¹ · Cᵀ per approssimare il kernel completo. 
                               MEM O(m² + Nm) nella variante eager, O(m²) nella lazy.
"""

import numpy as np
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel
from sklearn.cluster import MiniBatchKMeans

from abc import ABC, abstractmethod


class AbstractPairwiseDistance(ABC):
    """Interfaccia comune per tutte le strategie di distanza/similarità pairwise.
    
    Ogni sottoclasse deve implementare __getitem__(key) dove key = (rows, cols),
    e restituire una matrice (len(rows), len(cols)) con le distanze o similarità.
    """

    @abstractmethod
    def __getitem__(self, key) -> np.ndarray:
        pass

    @abstractmethod
    def pairwise_to(self, A, B) -> np.ndarray:
        """Calcola le distanze/similarità tra due matrici di feature arbitrarie.
        
        A differenza di __getitem__ (che lavora per indici), questo metodo
        accetta direttamente le feature vectors. Essenziale per la prediction,
        dove i pivot sono memorizzati come vettori e non come indici.
        
        :param A: Prima matrice, shape (n_a, D)
        :param B: Seconda matrice, shape (n_b, D)
        :return:  Matrice di distanze/similarità, shape (n_a, n_b)
        """
        pass

    def get_usage_stats(self):
        """Restituisce statistiche sull'utilizzo. Default: tracking non supportato."""
        return "Tracking non supportato per questa strategia."

class NaivePairwiseDistance(AbstractPairwiseDistance):
    """Calcola e memorizza l'intera matrice delle distanze N×N al momento della creazione.
    
    Le query sono istantanee (semplice slicing), ma la costruzione richiede O(N²) 
    sia in tempo che in memoria. Adatto per dataset piccoli (N < ~5000).
    """

    def __init__(self, X, metric='euclidean'):
        """Precalcola la matrice completa delle distanze.
        
        :param X:      Dataset di input, shape (N, D)
        :param metric: Metrica sklearn (es. 'euclidean', 'manhattan', 'cosine')
        """
        self.X = X
        self.metric = metric
        self.distance_matrix = pairwise_distances(X, metric=metric)
        self.shape = (X.shape[0], X.shape[0])

    def __getitem__(self, key):
        """Restituisce la sotto-matrice delle distanze per le righe e colonne specificate."""
        rows, cols = key
        return self.distance_matrix[np.ix_(rows, cols)]

    def pairwise_to(self, A, B):
        """Calcola distanze tra due matrici con la stessa metrica."""
        return pairwise_distances(A, B, metric=self.metric)

    def for_new_data(self, X_new):
        """Crea una nuova istanza con la stessa metrica ma per dati nuovi.
        
        :param X_new: Nuovi dati, shape (M, D)
        :return:      Nuova istanza NaivePairwiseDistance su X_new
        """
        return NaivePairwiseDistance(X_new, metric=self.metric)

class LazyPairwiseDistance(AbstractPairwiseDistance):
    """Calcola le distanze on-demand, senza allocare la matrice N×N.
    
    Non memorizza nulla in costruzione (RAM ~0). Ad ogni chiamata di __getitem__
    ricalcola le distanze solo per la sotto-matrice richiesta.
    Opzionalmente tiene traccia di quali coppie (i, j) sono state calcolate.
    """

    def __init__(self, X, metric='euclidean', track_usage=True):
        """Inizializza la strategia lazy.
        
        :param X:           Dataset di input, shape (N, D)
        :param metric:      Metrica sklearn (es. 'euclidean', 'cosine')
        :param track_usage: Se True, tiene una maschera booleana N×N per registrare
                            quali coppie sono state calcolate. Utile per debug/analisi,
                            ma occupa N² byte di RAM (es. N=10k → 100 MB).
        """
        self.X = X
        self.shape = (X.shape[0], X.shape[0])
        self.metric = metric
        self.track_usage = track_usage

        self.visited_mask = np.zeros(self.shape, dtype=bool) if track_usage else None

    def __getitem__(self, key):
        """Calcola e restituisce le distanze per la sotto-matrice (rows, cols).
        
        :param key: Tupla (rows, cols) con indici numpy o liste.
        :return:    Matrice delle distanze, shape (len(rows), len(cols)).
        """
        rows, cols = key

        subset_A = self.X[rows] 
        subset_B = self.X[cols]

        # Forzo il risultato a 2D (quindi anche quando l'indice è uno scalare)
        if subset_A.ndim == 1: subset_A = subset_A.reshape(1, -1)
        if subset_B.ndim == 1: subset_B = subset_B.reshape(1, -1)

        if self.track_usage:
            self._update_visited_mask(rows, cols)

        return pairwise_distances(subset_A, subset_B, metric=self.metric)

    def _update_visited_mask(self, rows, cols):
        """Segna nella maschera booleana le coppie (i, j) appena calcolate.
        
        Gestisce sia fancy indexing (liste/array) che slice/scalari,
        usando np.ix_ quando entrambi gli indici sono sequenze.
        """
        is_r_seq = not isinstance(rows, (int, np.integer, slice))
        is_c_seq = not isinstance(cols, (int, np.integer, slice))

        if is_r_seq and is_c_seq:
            # Entrambi sono liste/array → serve np.ix_ per creare la griglia
            try:
                r_arr = np.asanyarray(rows).flatten()
                c_arr = np.asanyarray(cols).flatten()
                self.visited_mask[np.ix_(r_arr, c_arr)] = True
            except Exception as e:
                print(f"Warning mask update: {e}")
        else:
            # Almeno uno è scalare o slice → numpy gestisce il broadcasting
            try:
                self.visited_mask[rows, cols] = True
            except IndexError:
                 print(f"Warning: Indici fuori range nel tracking. Shape: {self.shape}")

    def get_usage_stats(self):
        """Restituisce una stringa con la percentuale di coppie già calcolate.
        
        :return: es. 'Celle visitate: 1500/10000 (15.00%)'
        """
        if not self.track_usage:
            return "Tracking disabilitato."
        
        visited_count = np.sum(self.visited_mask)
        total_count = self.shape[0] * self.shape[1]
        return f"Celle visitate: {visited_count}/{total_count} ({visited_count/total_count:.2%})"

    def pairwise_to(self, A, B):
        """Calcola distanze tra due matrici con la stessa metrica."""
        return pairwise_distances(A, B, metric=self.metric)

    def for_new_data(self, X_new):
        """Crea una nuova istanza con la stessa metrica ma per dati nuovi.
        
        Il tracking è disabilitato sulla copia (in predizione non serve).
        
        :param X_new: Nuovi dati, shape (M, D)
        :return:      Nuova istanza LazyPairwiseDistance su X_new
        """
        return LazyPairwiseDistance(X_new, metric=self.metric, track_usage=False)
        
        
class NystromLazySimilarity(AbstractPairwiseDistance):
    """Approssimazione di Nyström per la matrice di similarità (kernel).
    
    Idea chiave: seleziona m << N punti "landmark" dal dataset, calcola il kernel
    solo tra landmarks (matrice W, m×m) e tra ogni punto e i landmarks (mat. C, N×m).
    L'intero kernel N×N viene approssimato come:
    
        K ≈ C · W⁻¹ · Cᵀ
    
    Due modalità di funzionamento:
      - Lazy  (precompute_embeddings=False): calcola C_rows e C_cols ad ogni query.
      - Eager (precompute_embeddings=True):  precalcola gli embedding Z (N×m) tali che
        K ≈ Z · Zᵀ, rendendo le query un semplice prodotto matriciale.
    
    Complessità:
      - Costruzione:  O(N·m) per C, O(m³) per inversione di W
      - Query lazy:   O(|rows|·m + |cols|·m) per ogni chiamata
      - Query eager:  O(|rows|·|cols|·m) (dot product)
      - RAM lazy:     O(m²) (solo W e W⁻¹)
      - RAM eager:    O(N·m) (embedding Z precalcolato)
    """

    def __init__(self, X, 
                 n_components=50, 
                 precompute_embeddings=False,
                 selector='random', 
                 gamma=None, 
                 kernel='rbf', 
                 random_state=None,
                 return_distance=True,
                 # Se passati, l'oggetto viene considerato già `fitted`
                 landmarks=None, W_inv=None,

        ):
        """
        :param X:                    Dataset di input, shape (N, D)
        :param n_components:         Numero di landmarks m da selezionare (clamped a N se > N)
        :param precompute_embeddings: Se True, precalcola Z (N×m) per query veloci via Z·Zᵀ.
                                      Se False, calcola il kernel on-demand ad ogni query.
        :param selector:             Strategia di selezione dei landmarks:
                                       'random'           – campionamento casuale uniforme
                                       'farthest_point'   – greedy: prende il punto più lontano
                                       'kmeans_instances' – MiniBatch K-Means + istanza più vicina
        :param gamma:                Parametro γ per il kernel RBF (None = default sklearn: 1/D)
        :param kernel:               Tipo di kernel: 'rbf' o 'linear'
        :param random_state:         Seed per riproducibilità
        """
        self.X = X
        self.shape = (X.shape[0], X.shape[0])
        self.selector = selector
        self.gamma = 'scale'
        self.kernel = kernel
        self.return_distance = return_distance

        self.n_components = min(n_components, X.shape[0])
        if n_components > X.shape[0]:
            print(f"Warning: n_components ({n_components}) > N ({X.shape[0]}), clamped a N")
        
        ##### LOGICA CONTROLLO ####

        # Caso modello già fittato (Inferenza)
        if landmarks is not None and W_inv is not None:
            # Controllo sulla dimensione dei landmarks rispetto a quella dei nuovi dati
            if X.shape[1] != landmarks.shape[1]:
                raise ValueError(f"Dimensione feature non corrispondente: {X.shape[1]} vs {landmarks.shape[1]}")

            self.landmarks = landmarks
            self.W_inv     = W_inv

        # Caso Training
        else: 
            # 1. Selezione dei landmarks (m punti dal dataset)
            self.landmarks = self._select_landmarks(self.selector, random_state=random_state)
            
            # 2. Kernel tra landmarks: W = K(landmarks, landmarks), shape (m, m)
            self.W = self._compute_kernel(self.landmarks, self.landmarks)
            
            # 3. Pseudo-inversa di W (pinv per stabilità se W è quasi-singolare)
            self.W_inv = np.linalg.pinv(self.W)

            # 4. (Opzionale) Precalcolo degli embedding Z tali che K ≈ Z·Zᵀ
            self.Z = self.get_embeddings() if precompute_embeddings else None

    def get_embeddings(self):
        """Calcola gli embedding Z (N×m) tali che K ≈ Z · Zᵀ.
        
        Steps:
          1. C = K(X, landmarks), shape (N, m)
          2. Decomposizione spettrale di W: W = U·Λ·Uᵀ
          3. Scarta autovalori ≈ 0 (stabilità numerica)
          4. Z = C · U · Λ^(-1/2)
        
        :return: Matrice Z, shape (N, m_effective) dove m_effective ≤ m
        """
        # Kernel tra tutti i punti e i landmarks
        C = self._compute_kernel(self.X, self.landmarks)  # (N, m)
        
        # Decomposizione spettrale simmetrica di W
        # Λ(m,)   U(m,m)
        evalues, evects = np.linalg.eigh(self.W)  
        
        # Rimozione autovalori troppo piccoli (instabilità numerica)
        mask = evalues > 1e-12
        evalues = evalues[mask]
        U = evects[:, mask]  # (m, m_eff)
        
        # Λ^(-1/2): per proiettare nello spazio delle feature del kernel
        Lambda_inv_sqrt = np.diag(1.0 / np.sqrt(evalues))  # (m_eff, m_eff)
        
        # Z = C · U · Λ^(-1/2)  →  K ≈ Z · Zᵀ
        Z = C @ U @ Lambda_inv_sqrt  # (N, m_eff)
        
        return Z

    def _select_landmarks(self, selector, random_state):
        """Seleziona m punti rappresentativi (landmarks) dal dataset.
        
        :param selector:     Strategia: 'random', 'farthest_point', 'kmeans_instances'
        :param random_state: Seed per riproducibilità
        :return:             Array (m, D) con le coordinate dei landmarks scelti
        """
        N = self.X.shape[0]
        rng = np.random.default_rng(random_state)

        if selector == "random":
            # Campionamento casuale uniforme senza reinserimento
            landmark_idx = rng.choice(N, size=self.n_components, replace=False)

        elif selector == "farthest_point":
            # Farthest Point Sampling (greedy):
            # Ad ogni iterazione, aggiunge il punto che massimizza la distanza
            # minima da tutti i landmarks già selezionati.
            # Produce landmarks ben distribuiti nello spazio, ma è O(m·N).
            # Ref: https://medium.com/@konyakinsergey/farthest-point-sampling-for-k-means-clustering-23a6dfc2dfb1
            
            landmark_idx = np.empty(self.n_components, dtype=int)
            landmark_idx[0] = rng.choice(N)  # Primo landmark casuale

            # Per ogni punto, traccia la distanza dal landmark più vicino
            min_distances = np.full(N, np.inf)
            
            for i in range(1, self.n_components):
                # Distanza euclidea^2 di ogni punto dall'ultimo landmark aggiunto
                last_added = self.X[landmark_idx[i-1]]
                dist_to_last = np.sum((self.X - last_added)**2, axis=1)
                
                # Aggiornamento: per ogni punto, tieni solo la distanza dal landmark PIÙ vicino
                min_distances = np.minimum(min_distances, dist_to_last)
                
                # Scegli il punto con la distanza minima più GRANDE (il più lontano da tutti)
                landmark_idx[i] = np.argmax(min_distances) 

        elif selector == "kmeans_instances":
            # MiniBatch K-Means → istanze reali più vicine ai centroidi.
            # Approssima la selezione K-Medoids: trova i centroidi astratti,
            # poi mappa ciascuno all'istanza reale più vicina nel dataset.
            
            kmeans = MiniBatchKMeans(
                n_clusters=self.n_components, 
                random_state=random_state, 
                batch_size=1024,
                n_init="auto"
            )
            kmeans.fit(self.X)
            
            # Mappa ogni centroide astratto → istanza più vicina
            landmark_idx = pairwise_distances_argmin(kmeans.cluster_centers_, self.X)
            
            # Rimuovi eventuali duplicati 
            landmark_idx = np.unique(landmark_idx)
            
            # compensa (se necessario) con campionamento casuale
            if len(landmark_idx) < self.n_components:
                available_idx = np.setdiff1d(np.arange(N), landmark_idx)
                new_idx = rng.choice(available_idx, 
                                size=self.n_components - len(landmark_idx),
                                replace=False
                        )
                landmark_idx = np.concatenate([landmark_idx, new_idx])

        else:
            raise ValueError(f"Selector '{selector}' non supportato. Usa: 'random', 'farthest_point', 'kmeans_instances'.")

        return self.X[landmark_idx]



    def _compute_kernel(self, A, B):
        """Calcola la matrice kernel tra due insiemi di punti.
        
        :param A: Primo insieme, shape (n_a, D)
        :param B: Secondo insieme, shape (n_b, D)
        :return:  Matrice kernel, shape (n_a, n_b)
        :raises ValueError: Se il tipo di kernel non è supportato
        """
        if self.kernel == 'rbf':
            return rbf_kernel(A, B, gamma=self.gamma)
        elif self.kernel == 'linear':
            return linear_kernel(A, B)
        else:
            raise ValueError(f"Kernel '{self.kernel}' non supportato. Usa: 'rbf', 'linear'.")


    def _similarity_to_distance(self, K):
        """Converte una matrice di similarità kernel in distanza.
        
        Per kernel normalizzati (K(x,x) = 1, come RBF):
            d(x,y) = sqrt(2 * (1 - K(x,y)))
        
        Il clamp con max(0, ...) gestisce approssimazioni Nyström che 
        possono produrre K leggermente > 1.
        
        :param K: Matrice di similarità, shape (n, m)
        :return:  Matrice di distanza, shape (n, m)
        """
        return np.sqrt(np.maximum(0, 2 * (1 - K)))

    def __getitem__(self, key):
        """Restituisce la sotto-matrice di similarità o distanza approssimata.
        
        Se return_distance=True:  restituisce d = sqrt(2(1 - K))
        Se return_distance=False: restituisce la similarità kernel K
        
        :param key: Tupla (rows, cols) con indici numpy o liste.
        :return:    Matrice shape (len(rows), len(cols)).
        """
        rows, cols = key

        # ── Strategia Eager: dot product sugli embedding precalcolati ──
        if self.Z is not None:
            K = self.Z[rows] @ self.Z[cols].T
            return self._similarity_to_distance(K) if self.return_distance else K

        # ── Strategia Lazy: calcolo on-demand via formula di Nyström ──
        subset_A = self.X[rows]
        subset_B = self.X[cols]

        if subset_A.ndim == 1: subset_A = subset_A.reshape(1, -1)
        if subset_B.ndim == 1: subset_B = subset_B.reshape(1, -1)

        # C_rows = K(subset_A, landmarks)  → shape (|rows|, m)
        C_rows = self._compute_kernel(subset_A, self.landmarks)
        # C_cols = K(subset_B, landmarks)  → shape (|cols|, m)
        # NB: il kernel è simmetrico, quindi K(B, L) = K(L, B)ᵀ
        C_cols = self._compute_kernel(subset_B, self.landmarks)
        
        # Formula Nyström: K_approx = C_rows · W⁻¹ · C_colsᵀ  → shape (|rows|, |cols|)
        K = (C_rows @ self.W_inv) @ C_cols.T
        return self._similarity_to_distance(K) if self.return_distance else K

    def pairwise_to(self, A, B):
        """Calcola distanze/similarità kernel tra due matrici di feature arbitrarie.
        
        Usa la formula Nyström: K(A,B) ≈ C_A · W⁻¹ · C_Bᵀ
        dove C_A = K(A, landmarks), C_B = K(B, landmarks).
        
        :param A: Prima matrice, shape (n_a, D)
        :param B: Seconda matrice, shape (n_b, D)
        :return:  Matrice shape (n_a, n_b) — distanza o similarità in base a return_distance
        """
        if A.ndim == 1: A = A.reshape(1, -1)
        if B.ndim == 1: B = B.reshape(1, -1)

        C_A = self._compute_kernel(A, self.landmarks)
        C_B = self._compute_kernel(B, self.landmarks)
        K = (C_A @ self.W_inv) @ C_B.T
        return self._similarity_to_distance(K) if self.return_distance else K

    def for_new_data(self, X_new):
        # Creiamo il nuovo oggetto passando i landmarks e W_inv già pronti
        return NystromLazySimilarity(
            X=X_new, # <-- Nuovi dati
            n_components=self.n_components,
            precompute_embeddings=(self.Z is not None),
            selector=self.selector,
            gamma=self.gamma,
            kernel=self.kernel,
            return_distance=self.return_distance,

            # Passaggio diretto, non devo ricalcolarli
            landmarks=self.landmarks, W_inv=self.W_inv         
        )

# ═══════════════════════════════════════════════════════════════════════
# Utilità di benchmarking (usata solo se il file viene eseguito direttamente)
# ═══════════════════════════════════════════════════════════════════════

import tracemalloc

def measure_memory(cls_factory, label):
    """Misura la memoria allocata dalla creazione di un oggetto.
    
    Usa tracemalloc per confrontare due snapshot (prima e dopo la creazione)
    e calcola la differenza netta in MB.
    
    :param cls_factory: Funzione senza argomenti che crea l'oggetto da misurare.
    :param label:       Etichetta da stampare nel report.
    :return:            L'oggetto creato.
    """
    tracemalloc.start()
    
    snapshot1 = tracemalloc.take_snapshot()
    obj = cls_factory()
    snapshot2 = tracemalloc.take_snapshot()
    
    current, peak = tracemalloc.get_traced_memory()
    stats = snapshot2.compare_to(snapshot1, 'lineno')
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

