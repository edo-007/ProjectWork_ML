import numpy as np
from numba import njit

__all__ = ["EqualFreq", "EntropyMDL"]

# ---------------------------------------------------------------------------
# _build_contingency_njit
#
# Costruisce la matrice di contingenza (N_valori_distinti x K_classi) con un
# singolo loop scalare compilato da Numba.
#
# Rispetto alla versione precedente (np.unique + np.add.at):
#   - niente boxing/unboxing Python per ogni elemento
#   - niente dizionari hash — usa gli indici inversi da np.unique
#   - un solo passaggio sui dati invece di tre (unique x, unique y, add.at)
#   - alloca solo l'array di output, zero temporanei intermedi
# ---------------------------------------------------------------------------

@njit(cache=True, boundscheck=False)
def _build_contingency_njit(x_inv, y_inv, n_xvals, K):
    """
    Riempie la matrice di contingenza (n_xvals, K) dagli indici inversi
    precalcolati da np.unique con return_inverse=True.
    """
    C = np.zeros((n_xvals, K), dtype=np.float64)
    for i in range(len(x_inv)):
        C[x_inv[i], y_inv[i]] += 1.0
    return C


# ---------------------------------------------------------------------------
# _mdl_cuts_iterative
#
# Cuore dell'algoritmo MDL: sostituisce la ricorsione Python con uno stack
# esplicito gestito interamente dentro @njit.
#
# Vantaggi rispetto alla versione ricorsiva precedente:
#   1. Niente frame Python per ogni livello — lo stack e' un array Numba
#   2. Niente slice di array (C[:cut], C[cut:]) — si lavora con indici (lo, hi)
#      sullo stesso array C originale, zero copie
#   3. cumsum calcolato incrementalmente nello sweep, non riallocato da capo
#      ad ogni sottoarray
#   4. Tutto il codice (loop candidati, calcolo entropie, criterio MDL,
#      gestione stack) gira come un unico blocco LLVM nativo
# ---------------------------------------------------------------------------

@njit(cache=True, boundscheck=False)
def _mdl_cuts_iterative(C, force):
    """
    Discretizzazione MDL (Fayyad & Irani 1993) su matrice di contingenza C.

    Parametri
    ----------
    C     : (N, K) float64 — conteggi di classe per ogni valore distinto ordinato
    force : bool — se True, forza almeno un cut anche se il gain non supera MDL

    Ritorna
    -------
    cuts : array 1D int64 con gli indici di cut (riferiti alle righe di C)
    """
    N_vals = C.shape[0]
    K      = C.shape[1]
    log2   = 1.0 / np.log(2.0)

    # Buffer risultati: al massimo N_vals-1 cut possibili
    cuts_buf = np.empty(N_vals, dtype=np.int64)
    n_cuts   = 0

    # Stack iterativo: ogni frame e' (lo, hi, is_forced)
    # Usiamo tre array paralleli (Numba non supporta struct eterogenee in array)
    # Dimensione massima stack = 2 * N_vals (ogni cut genera al piu' 2 figli)
    stack_lo     = np.empty(2 * N_vals, dtype=np.int64)
    stack_hi     = np.empty(2 * N_vals, dtype=np.int64)
    stack_forced = np.empty(2 * N_vals, dtype=np.bool_)
    sp = 0

    stack_lo[sp]     = 0
    stack_hi[sp]     = N_vals
    stack_forced[sp] = force
    sp += 1

    while sp > 0:
        sp -= 1
        lo     = stack_lo[sp]
        hi     = stack_hi[sp]
        forced = stack_forced[sp]

        seg_len = hi - lo
        if seg_len <= 1:
            continue

        # --------------------------------------------------------------
        # Distribuzione totale del segmento [lo, hi)
        # --------------------------------------------------------------
        S_c = np.zeros(K, dtype=np.float64)
        for r in range(lo, hi):
            for c in range(K):
                S_c[c] += C[r, c]

        N_seg = 0.0
        for c in range(K):
            N_seg += S_c[c]

        if N_seg == 0.0:
            continue

        k = 0.0
        for c in range(K):
            if S_c[c] > 0.0:
                k += 1.0

        if k <= 1.0:
            continue  # segmento puro

        # Entropia totale del segmento
        ES = 0.0
        for c in range(K):
            p = S_c[c] / N_seg
            if p > 0.0:
                if p > 1.0:
                    p = 1.0
                ES -= p * np.log(p) * log2

        # --------------------------------------------------------------
        # Sweep su tutti i cut candidati con cumsum incrementale
        # S1 cresce riga per riga — niente riallocazioni
        # --------------------------------------------------------------
        best_E   = 1e300
        best_cut = -1
        best_ES1 = 0.0
        best_ES2 = 0.0

        S1   = np.zeros(K, dtype=np.float64)
        N1   = 0.0

        for idx in range(lo, hi - 1):
            for c in range(K):
                v     = C[idx, c]
                S1[c] += v
                N1    += v

            N2 = N_seg - N1
            if N1 == 0.0 or N2 == 0.0:
                continue

            e1 = 0.0
            for c in range(K):
                p = S1[c] / N1
                if p > 0.0:
                    if p > 1.0:
                        p = 1.0
                    e1 -= p * np.log(p) * log2

            e2 = 0.0
            for c in range(K):
                p = (S_c[c] - S1[c]) / N2
                if p > 0.0:
                    if p > 1.0:
                        p = 1.0
                    e2 -= p * np.log(p) * log2

            E_split = (N1 * e1 + N2 * e2) / N_seg

            if E_split < best_E:
                best_E   = E_split
                best_cut = idx + 1   # indice globale in C
                best_ES1 = e1
                best_ES2 = e2

        if best_cut == -1:
            continue

        # --------------------------------------------------------------
        # Criterio MDL
        # --------------------------------------------------------------
        Gain = ES - best_E

        S1_c = np.zeros(K, dtype=np.float64)
        for r in range(lo, best_cut):
            for c in range(K):
                S1_c[c] += C[r, c]

        k1 = 0.0
        k2 = 0.0
        for c in range(K):
            if S1_c[c] > 0.0:
                k1 += 1.0
            if S_c[c] - S1_c[c] > 0.0:
                k2 += 1.0

        delta = np.log2(3.0 ** k - 2.0) - (
            k * ES - k1 * best_ES1 - k2 * best_ES2
        )
        mdl_thresh = (np.log2(N_seg - 1.0) + delta) / N_seg

        accept = (N_seg > 1.0) and (Gain > mdl_thresh)

        if accept:
            cuts_buf[n_cuts] = best_cut
            n_cuts += 1

            if k1 > 1.0 and best_cut - lo > 1:
                stack_lo[sp]     = lo
                stack_hi[sp]     = best_cut
                stack_forced[sp] = False
                sp += 1

            if k2 > 1.0 and hi - best_cut > 1:
                stack_lo[sp]     = best_cut
                stack_hi[sp]     = hi
                stack_forced[sp] = False
                sp += 1

        elif forced:
            cuts_buf[n_cuts] = best_cut
            n_cuts += 1

    result = cuts_buf[:n_cuts].copy()
    result.sort()
    return result


# ---------------------------------------------------------------------------
# Wrapper Python — prepara i dati e chiama i kernel Numba
# ---------------------------------------------------------------------------

def _build_contingency_fast(x, y):
    """
    Usa np.unique per ottenere gli indici inversi (codice C NumPy),
    poi delega il loop di accumulo a _build_contingency_njit (Numba).
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y)

    x_vals, x_inv = np.unique(x, return_inverse=True)
    y_vals, y_inv = np.unique(y, return_inverse=True)

    x_inv = x_inv.astype(np.int64)
    y_inv = y_inv.astype(np.int64)

    C = _build_contingency_njit(x_inv, y_inv, len(x_vals), len(y_vals))
    return x_vals, C


# ---------------------------------------------------------------------------
# Classi pubbliche — interfaccia identica all'originale
# ---------------------------------------------------------------------------

class EqualFreq:
    """Discretizzazione in intervalli con numero approssimativamente uguale di campioni."""
    def __init__(self, n=4):
        self.n = n

    def __call__(self, data, attribute_idx=0):
        """
        :param data: np.ndarray, shape (N,) or (N, D). Se 2D, usa attribute_idx.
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
        return np.unique(points).tolist()


class EntropyMDL:
    """
    Discretizzazione MDL (Fayyad & Irani 1993): split ricorsivi che
    minimizzano l'entropia di classe, arrestati dal criterio MDL.
    """
    def __init__(self, force=False):
        self.force = force

    def __call__(self, x, y):
        """
        :param x: np.ndarray shape (N,) — valori della feature.
        :param y: np.ndarray shape (N,) — etichette di classe.
        :return: Lista ordinata di cut point.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)

        mask = np.isfinite(x)
        x, y = x[mask], y[mask]

        if len(x) == 0:
            return []

        values, C = _build_contingency_fast(x, y)
        cut_ind   = _mdl_cuts_iterative(C, self.force)

        if len(cut_ind) == 0:
            return []

        points = (values[cut_ind] + values[cut_ind - 1]) / 2.0
        return sorted(set(points.tolist()))


# ---------------------------------------------------------------------------
# Warm-up: forza la compilazione JIT all'import cosi' la prima chiamata
# reale non paga il costo LLVM (~0.5-1 s una tantum)
# ---------------------------------------------------------------------------

def _warmup():
    _x = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], dtype=np.float64)
    _y = np.array([0,   0,   1,   1,   0,   1  ])
    _xv, _C = _build_contingency_fast(_x, _y)
    _mdl_cuts_iterative(_C, False)
    _mdl_cuts_iterative(_C, True)

_warmup()
