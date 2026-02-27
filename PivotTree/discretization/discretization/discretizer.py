import numpy as np

__all__ = ["EqualFreq", "EntropyMDL"]

class EqualFreq:
    """Discretizzazione in intervalli con numero approssimativamente uguale di campioni."""
    def __init__(self, n=4):
        self.n = n

    def __call__(self, data, attribute_idx=0):
        """
        :param data: np.ndarray, shape (N,) or (N, D). Se 2D, usa attribute_idx (default 0).
        :return: Lista di cut points (bin edges interni).
        """
        if data.ndim == 2:
            x = data[:, attribute_idx]
        else:
            x = data
            
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return []
            
        percentiles = np.linspace(0, 100, self.n + 1)[1:-1]
        points = np.percentile(x, percentiles)
        points = np.unique(points).tolist()
        return points


class EntropyMDL:
    """
    Discretizzazione in intervalli inferiti tramite split ricorsivi che
    minimizzano l'entropia di classe (criterio MDL di Fayyad & Irani, 1993).
    """
    def __init__(self, force=False):
        self.force = force

    def __call__(self, x, y):
        """
        :param x: np.ndarray, shape (N,) — valori della feature.
        :param y: np.ndarray, shape (N,) — etichette di classe.
        :return: Lista ordinata di cut point.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        
        # Filtra invalidi
        mask = np.isfinite(x)
        x, y = x[mask], y[mask]
        
        if len(x) == 0:
            return []
            
        # Ordina rispetto a x
        order = np.argsort(x)
        x, y = x[order], y[order]
        
        cut_indices = self._entropy_discretize_sorted(x, y, self.force)
        
        points = []
        for idx in sorted(cut_indices):
            # cut_index: punto di split. S1 contiene elementi < idx.
            # Il mid-point del cut è tra idx-1 e idx
            pt = (x[idx] + x[idx - 1]) / 2.0
            points.append(pt)
            
        return sorted(list(set(points)))

    @classmethod
    def _entropy(cls, counts):
        """Calcola l'entropia di Shannon dato un array di conteggi."""
        counts = np.asarray(counts, dtype=float)
        S = np.sum(counts)
        if S == 0:
            return 0.0
        p = counts / S
        p = p[p > 0]
        return -np.sum(p * np.log2(p))

    @classmethod
    def _entropy_discretize_sorted(cls, x, y, force):
        N = len(y)
        if N <= 1:
            return []

        classes = np.unique(y)
        K = len(classes)
        
        if K <= 1:
            return []  # pura
            
        # Calcolo distribuzione classi totale
        S_c = np.array([(y == c).sum() for c in classes])
        ES = cls._entropy(S_c)
        
        # Troviamo i boundary candidate (dove cambia il valore di y o di x)
        # Fayyad Irani dicono che i cut ottimi sono sempre ai bordi di classe,
        # ma per x continui dobbiamo assicurarci x[i] != x[i-1].
        candidates = []
        for i in range(1, N):
            if x[i] != x[i-1] and y[i] != y[i-1]:
                candidates.append(i)
                
        if not candidates:
            # Nessun boundary valido (forse x tutti uguali o y tutti uguali)
            # fallback: cerco variazioni solo di x
            for i in range(1, N):
                if x[i] != x[i-1]:
                    candidates.append(i)
            if not candidates:
                return []

        best_gain = -np.inf
        best_cut = -1
        best_ES1, best_ES2 = 0, 0
        best_S1c, best_S2c = None, None

        for idx in candidates:
            y1 = y[:idx]
            y2 = y[idx:]
            
            S1_c = np.array([(y1 == c).sum() for c in classes])
            S2_c = np.array([(y2 == c).sum() for c in classes])
            
            N1, N2 = len(y1), len(y2)
            
            ES1 = cls._entropy(S1_c)
            ES2 = cls._entropy(S2_c)
            
            E_split = (N1 / N) * ES1 + (N2 / N) * ES2
            Gain = ES - E_split
            
            if Gain > best_gain:
                best_gain = Gain
                best_cut = idx
                best_ES1, best_ES2 = ES1, ES2
                best_S1c, best_S2c = S1_c, S2_c

        if best_cut == -1:
            return []

        # Criterio MDL
        k = float(np.sum(S_c > 0))
        k1 = float(np.sum(best_S1c > 0))
        k2 = float(np.sum(best_S2c > 0))

        delta = np.log2(3 ** k - 2) - (k * ES - k1 * best_ES1 - k2 * best_ES2)
        mdl_thresh = (np.log2(N - 1) + delta) / N

        if N > 1 and best_gain > mdl_thresh and best_cut > 0 and best_cut < N:
            left = cls._entropy_discretize_sorted(x[:best_cut], y[:best_cut], force)
            right = cls._entropy_discretize_sorted(x[best_cut:], y[best_cut:], force)
            return left + [best_cut] + [i + best_cut for i in right]
        elif force and best_cut > 0 and best_cut < N:
            return [best_cut]
        else:
            return []


