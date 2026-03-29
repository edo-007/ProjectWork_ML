from RuleTree import *


# import kmedoids
import random
import math
import time

# from scipy.sparse import csc_matrix
import numpy as np
from colorama import Back, Style 
from sklearn.metrics import pairwise_distances

from distance_methods import NaivePairwiseDistance, LazyPairwiseDistance, AbstractPairwiseDistance

class DistanceMatrixView:
    """
    Una vista (view) lazy su una sottomatrice delle distanze.
    
    Permette a RandomRuleStumpForest di eseguire sottocampionamento (slicing)
    agendo come un array NumPy, ma delegando il calcolo effettivo delle 
    distanze alla matrice sottostante solo quando le righe/colonne vengono
    effettivamente indicizzate durante il bootstrap.
    """
    def __init__(self, distance_matrix: AbstractPairwiseDistance, row_indices: np.ndarray, col_indices: np.ndarray):
        self.distance_matrix = distance_matrix
        self.row_indices = np.asarray(row_indices)
        self.col_indices = np.asarray(col_indices)
        self.shape = (len(self.row_indices), len(self.col_indices))

    def __getitem__(self, key):
        """
        Intercetta lo slicing (es. X[np.ix_(rows, cols)] o X[:, cols])
        e mappa gli indici locali della vista agli indici globali interi
        per il calcolo tramite distance_matrix.
        """
        if isinstance(key, tuple):
            if len(key) == 2:
                r_key, c_key = key
            else:
                raise IndexError(f"Too many indices for DistanceMatrixView: {len(key)}")
        else:
            r_key = key
            c_key = slice(None)

        # Mappatura indici riga
        if isinstance(r_key, slice):
            global_rows = self.row_indices[r_key]
        elif isinstance(r_key, (int, np.integer)):
            global_rows = [self.row_indices[r_key]]
        else: # array/list di indici
            global_rows = self.row_indices[np.asarray(r_key).ravel()]

        # Mappatura indici colonna
        if isinstance(c_key, slice):
            global_cols = self.col_indices[c_key]
        elif isinstance(c_key, (int, np.integer)):
            global_cols = [self.col_indices[c_key]]
        else: # array/list di indici
            global_cols = self.col_indices[np.asarray(c_key).ravel()]

        # Otteniamo la sottomatrice (reale calcolo)
        res = self.distance_matrix[global_rows, global_cols]

        # Squeeze intelligente per rispettare il comportamento NumPy (1D, scalari ecc.)
        squeeze_axis = []
        if isinstance(r_key, (int, np.integer)): squeeze_axis.append(0)
        if isinstance(c_key, (int, np.integer)): squeeze_axis.append(1)
        
        if squeeze_axis:
            res = np.squeeze(res, axis=tuple(squeeze_axis))
            # Se squeeze produce un array scalare 0-D, ritorniamo lo scalare Python
            if res.ndim == 0:
                return res.item()

        return res


from discretization.discretization import EntropyMDLNumba as EntropyMDL, get_interval_distributions, build_compact_dataset

def pcolor(obj, title="Output", color=Back.GREEN):
    """
    Stampa un oggetto con un titolo e un colore di sfondo specifico.
    Gestisce diversamente array (1D) e matrici (2D).
    """
    
    # Imposta il colore e lo stile per il titolo
    if title != "":
        print(color + Style.BRIGHT + f"--- {title} ---" + Style.NORMAL)
    else: print(color)
    if isinstance(obj, np.ndarray) and obj.ndim > 1:
        print(obj)
    else:
        print(obj)

    print(Style.RESET_ALL)

def pariwise_computation(X, X_pivots, metric):
  start_time = time.process_time()
  X_reduced = pairwise_distances(X, X_pivots, metric)
  end_time = time.process_time()

  time_pairwise = end_time - start_time

  return X_reduced, time_pairwise


class RandomRuleStumpForest:
    """
    Un meta-estimatore che adatta una serie di Decision Stumps (alberi a livello singolo)
    su vari sottoinsiemi casuali del dataset e seleziona quello con la performance migliore.

    A differenza di una Random Forest classica che aggrega le predizioni di molti alberi 
    (tramite voto o media), questo algoritmo utilizza un approccio di "Random Search" 
    per isolare la singola regola di split (stump) più discriminante, minimizzando 
    l'impurità pesata dei nodi foglia risultanti.

    Parameters
    ----------
    n_estimators : int, default=100
        Il numero di alberi candidati (stumps) da generare e valutare.

    max_depth : int, default=1
        La profondità massima di ogni albero candidato. 
        Solitamente 1 per creare dei "Decision Stumps".

    max_nbr_nodes : int, default=32
        Il numero massimo di nodi consentiti nell'albero. 
        Utilizzato per limitare la complessità dell'albero.

    min_samples_leaf : int, default=3
        Il numero minimo di campioni richiesti per essere in un nodo foglia.

    min_samples_split : int, default=5
        Il numero minimo di campioni richiesti per dividere un nodo interno.

    model_type : str, default='clf'
        Il tipo di modello da utilizzare, 'clf'/'reg' 

    allow_oblique_splits : bool, default=False
        Se True, consente l'uso di split obliqui (combinazioni lineari di feature).

    force_oblique_splits : bool, default=False
        Se True, forza l'uso di split obliqui anche se non migliorano la purezza rispetto agli split paralleli agli assi.

    max_oblique_features : int, default=2
        Il numero massimo di feature da utilizzare in uno split obliquo.

    prune_tree : bool, default=True
        Se True, esegue il pruning dell'albero dopo la costruzione per ridurre l'overfitting.

    random_state : int, RandomState instance o None, default=None
        Controlla la casualità del bootstrap dei campioni e della selezione delle feature.
        Passare un int per risultati riproducibili attraverso diverse chiamate.

    verbose : bool, default=False
        Se True, stampa messaggi di log durante l'esecuzione.

    bootstrap : bool, default=False
        Se True, ogni albero candidato viene addestrato su un campione con 
        ripetizione (bootstrap) del dataset originale. Se False, viene usato 
        l'intero set di righe.

    max_features : int, default=100
        Il numero di feature da considerare quando si cerca la migliore scissione 
        per ogni candidato. Ogni iterazione selezionerà un sottoinsieme casuale 
        di queste dimensioni.

    max_samples : int, default=100
        Il numero di campioni da estrarre se `bootstrap` è True.

    save_trees : bool, default=False
        Se True, conserva tutti gli stimatori generati in una lista `estimators_`.
        Utile per debug o analisi della varianza, ma consuma più memoria.

    Attributes
    ----------
    best_estimator_ : RuleTree
        L'istanza di RuleTree che ha ottenuto la minore impurità pesata tra tutti
        i candidati generati. Questo è il modello che verrà usato per le predizioni.

    best_random_columns_ : ndarray of shape (n_features,)
        Gli indici delle feature che sono state utilizzate per addestrare il 
        `best_estimator_`.

    estimators_ : list of RuleTree
        La lista di tutti gli alberi generati. Popolata solo se `save_trees=True`.
    """

    def __init__(
            self,
            max_depth = 1,
            max_nbr_nodes = 32,
            min_samples_leaf = 3,
            min_samples_split = 5,
            model_type: str = 'clf',
            allow_oblique_splits: bool = False,
            force_oblique_splits: bool = False,
            max_oblique_features: int = 2,
            prune_tree: bool = True,
            random_state: int = None,
            n_jobs: int = 1,
            verbose= False,
            bootstrap: bool = False,
            n_estimators: int = 100,
            max_features: int = 100,
            max_samples: int = 100,
            save_trees: bool = False,
            discretize: bool = False

    ):

        self.max_depth = max_depth
        self.max_nbr_nodes = max_nbr_nodes
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.model_type = model_type
        self.allow_oblique_splits = allow_oblique_splits
        self.force_oblique_splits = force_oblique_splits
        self.max_oblique_features = max_oblique_features
        self.prune_tree = prune_tree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        # self.processPoolExecutor = None

        self.bootstrap = bootstrap
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_samples = max_samples
        self.save_trees = save_trees
        self.discretize = discretize

        random.seed(self.random_state)

        self.best_estimator_ = None
        self.best_random_columns_ = None

    # fit non convenzionale
    def fit(self, X,y):
        """
        Addestra un insieme di "stump" decisionali casuali e conserva il migliore.

        Questo metodo implementa una ricerca randomizzata per lo split (taglio) ottimale. 
        Addestra `n_estimators` alberi `RuleTree` indipendenti (di profondità 1), 
        ciascuno su un sottoinsieme casuale di feature (Random Subspace Method) e, 
        se `bootstrap` è True, su un sottoinsieme di campioni. 

        Lo stimatore che ottiene lo split con l'impurità ponderata più bassa viene 
        salvato come miglior stimatore in assoluto.

        Parametri
        ----------
        X : array-like di forma (n_campioni, n_feature)
            I campioni di input per l'addestramento.
        y : array-like di forma (n_campioni,)
            I valori target (etichette di classe).

        Valori Restituiti
        -------
        self : object
            Restituisce l'istanza stessa.

        Attributi Impostati
        --------------
        best_estimator_ : RuleTree
            Il singolo "stump" (alberello) che ha ottenuto l'impurità più bassa tra 
            tutti i tentativi effettuati.
        best_random_columns_ : ndarray di int
            Gli indici specifici delle colonne (feature) utilizzate per addestrare 
            il `best_estimator_`.
        """

        random_sample_seed = self.random_state

        estimators = {}
        best_estimator = None 
        best_impurity = np.inf
        best_random_columns = None


        compressed_column_data = []
        if self.discretize:
            n_features = X.shape[1]
            n_samples = X.shape[0]
            # print(f"\n>>> [DEBUG] Discretizing {n_features} features × {n_samples} samples ...")
            start_time_discr = time.time()
            for feat in range(n_features):
                feat_start = time.time()
                col_vals = X[:, feat]
                n_unique = len(np.unique(col_vals))
                if n_unique < self.min_samples_split:
                    # if feat < 5 or feat % 20 == 0:
                        # print(f"  [DEBUG] feat {feat}/{n_features}: {n_unique} unique vals < min_samples_split={self.min_samples_split}, SKIP")
                    continue

                # CLASSIFICAZIONE =====================

                # Logica generazione: prima tenta MDL standard (force=False),
                # se non trova cut points ritenta con force=True (fallback).
                # Se anche il fallback non produce cut points utili, la feature viene scartata.
                mdl_discretizer = EntropyMDL(force=False)
                cut_points = mdl_discretizer(col_vals, y)

                if len(cut_points) == 0:
                    mdl_discretizer_forced = EntropyMDL(force=True)
                    cut_points = mdl_discretizer_forced(col_vals, y)

                if len(cut_points) == 0:
                    # Nessun cut trovato nemmeno con force=True: feature non discriminativa, skip
                    feat_elapsed = time.time() - feat_start
                    # if feat < 5 or feat % 20 == 0 or feat_elapsed > 0.5:
                        # print(f"  [DEBUG] feat {feat}/{n_features}: {n_unique} unique vals, 0 cuts (anche con force), SKIP")
                    continue

                cp, distributions = get_interval_distributions(col_vals, y, cut_points)
                X_mini, y_mini, weights = build_compact_dataset(cp, distributions, strategy="cut_point")

                # feat_elapsed = time.time() - feat_start
                # if feat < 5 or feat % 20 == 0 or feat_elapsed > 0.5:
                    # print(f"  [DEBUG] feat {feat}/{n_features}: {n_unique} unique vals, {len(cut_points)} cuts, took {feat_elapsed:.3f}s")

                # Store dei dati
                compressed_column_data.append({
                    'feature_idx': feat,
                    'X_mini': X_mini,
                    'y_mini': y_mini,
                    'weights': weights,
                    # 'cut_points': cut_points
                })
            total_discr = time.time() - start_time_discr
            # print(f">>> [DEBUG] Discretization DONE: {len(compressed_column_data)} features kept in {total_discr:.2f}s")

        for _ in range(self.n_estimators):

            # Generazione di un RuleTree ==========================
            # Passiamo discretize=False per evitare che RuleTree rifaccia il binning
            # Forniamo discretize_cuts_ parziali col suo sample di feature
            rt = RuleTree(
                    max_depth = 1, 
                    prune_tree = False,
                    allow_oblique_splits = self.allow_oblique_splits, 
                    force_oblique_splits = self.force_oblique_splits,
                    max_oblique_features = self.max_oblique_features, 
                    random_state = random_sample_seed,
                )

            np.random.seed(random_sample_seed)

            # --- NUOVA LOGICA: Uso dei dati compressi (se disponibili)

            # print(self.discretize)
            # print(len(compressed_column_data))

            if self.discretize and len(compressed_column_data) > 0:

                # Scelta indice random
                chosen_dict_idx = np.random.choice(len(compressed_column_data))
                if random_sample_seed is not None: random_sample_seed += 1
                
                # Estrai i dati compressi
                chosen_data = compressed_column_data[chosen_dict_idx]
                X_mini = chosen_data['X_mini']
                y_mini = chosen_data['y_mini']
                weights = chosen_data['weights']
                feat_idx = chosen_data['feature_idx'] # Assicurati di salvarlo prima!
                
                # Imposta random_columns come un array di un solo elemento
                random_columns = np.array([feat_idx])
                
                # Fit sui dati mini. 
                # NOTA BENE: il tuo RuleTree deve supportare i pesi!
                rt.fit(X_mini, y_mini, weights)

            # --- VECCHIA LOGICA: Esecuzione standard su X ---
            else:
                random_columns = np.random.choice(range(X.shape[1]), 
                    size = self.max_features, 
                    replace = False
                )
                if random_sample_seed is not None: random_sample_seed += 1

                if not self.bootstrap:
                    rt.fit(X[: , random_columns], y)
                else:
                    np.random.seed(random_sample_seed)
                    random_rows = np.random.choice(range(X.shape[0]), size = self.max_samples)
                    if random_sample_seed is not None:
                        random_sample_seed += 1

                    rt.fit(X[np.ix_(random_rows, random_columns)], y[random_rows])

            # =====================================================
            # Valutazione dello split
            impurity_ob = rt.get_split_impurity()
            if impurity_ob < 0:
                continue
            elif impurity_ob < best_impurity:
                best_estimator = rt
                best_impurity = impurity_ob
                best_random_columns = random_columns

        self.best_estimator_ = best_estimator
        self.best_random_columns_ = best_random_columns

class PivotTreeNode:

    def __init__(self, idx, node_id, label, parent_id, is_leaf=False, clf=None, node_l=None, node_r=None,
                 samples=None, support=None, impurity=None, is_oblique=None,
                 X_pivot_discriminative = None, y_pivot_discriminative = None,
                 discriminative_pivot_names = None, discriminative_pivot_indexes = None,
                 X_pivot_descriptive = None, y_pivot_descriptive = None,
                 descriptive_pivot_names = None,  descriptive_pivot_indexes = None, pivot_used = None):

        self.idx = idx
        self.node_id = node_id
        self.label = label
        self.is_leaf = is_leaf
        self.clf = clf
        self.node_l = node_l
        self.node_r = node_r
        self.samples = samples
        self.support = support
        self.impurity = impurity
        self.is_oblique = is_oblique
        self.parent_id = parent_id

        self.X_pivot_discriminative = X_pivot_discriminative
        self.y_pivot_discriminative = y_pivot_discriminative
        self.discriminative_pivot_indexes = discriminative_pivot_indexes
        self.discriminative_pivot_names = discriminative_pivot_names

        self.X_pivot_descriptive = X_pivot_descriptive
        self.y_pivot_descriptive = y_pivot_descriptive
        self.descriptive_pivot_indexes = descriptive_pivot_indexes
        self.descriptive_pivot_names = descriptive_pivot_names


        self.pivot_used = pivot_used


    def set_descriptive_pivots(self, X,y,idsx):
        self.X_pivot_descriptive = X
        self.y_pivot_descriptive = y
        self.descriptive_pivot_indexes = idsx
        self.descriptive_pivot_names = ['node_id: ' + str(self.node_id) + ' medoid: ' + str(x) for x in (self.descriptive_pivot_indexes)] #name medoids
        
    def set_discriminatve_pivots(self, X,y,idsx):
        self.X_pivot_discriminative = X
        self.y_pivot_discriminative = y
        self.discriminative_pivot_indexes = idsx
        self.discriminative_pivot_names = ['node_id: ' + str(self.node_id) + ' medoid: ' + str(x) for x in (self.discriminative_pivot_indexes)] #name medoids


    def get_overall_pivots(self):

        if self.X_pivot_discriminative.size == 0: 
            return  self.X_pivot_descriptive
        else: 
            # axis=0 : concatenazione sulle righe
            return np.concatenate(
                [self.X_pivot_discriminative, self.X_pivot_descriptive],
                axis=0
            )


class PivotTree:

    def __init__(
            self,
            max_depth: int = 4,
            max_nbr_nodes: int = 32,
            min_samples_leaf: int = 3,
            min_samples_split: int = 5,
            max_nbr_values: Union[int, float] = np.inf,
            max_nbr_values_cat: Union[int, float] = np.inf,
            model_type: str = 'clf',
            allow_oblique_splits: bool = False,
            force_oblique_splits: bool = False,
            max_oblique_features: int = 2,
            prune_tree: bool = True,
            feature_names: list = None,
            precision: int = 2,
            cat_precision: int = 2,
            random_state: int = None,
            n_jobs: int = 1,
            verbose=False,
            pairwise_metric = 'euclidean',
            distance_matrix = None,
            pivot_oblique_choice_features = None, #fit a split to extract discriminative pivots from each class

            approximation: bool = True,  #set if must use an approximation random strategy
            n_estimators: int = 50, # used only in case of approximation
            bootstrap: bool = False,
            max_samples_approximation: int = 100,

            # Subsampled Split Finding:
            # Se il nodo ha piu' di split_subsample_min campioni, fitta lo stump
            # solo su un sotto-campione (ratio * N_nodo), poi applica lo split
            # trovato a tutti i campioni calcolando distanze solo verso il pivot scelto.
            split_subsample_ratio: float = None,   # None = disattivato, es. 0.3 = 30%
            split_subsample_min: int = 100,         # sotto questa soglia, usa tutti
            discretize: bool = False

    ):

        self.max_depth = max_depth
        self.max_nbr_nodes = max_nbr_nodes
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_nbr_values = max_nbr_values
        self.max_nbr_values_cat = max_nbr_values_cat
        self.model_type = model_type
        self.allow_oblique_splits = allow_oblique_splits
        self.force_oblique_splits = force_oblique_splits
        self.max_oblique_features = max_oblique_features
        self.prune_tree = prune_tree
        self.feature_names = feature_names
        self.precision = precision
        self.cat_precision = cat_precision
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.pairwise_metric = pairwise_metric
        self.distance_matrix = distance_matrix
        self.discretize = discretize

        # Serve a determinare se, durante la fase di selezione dei pivot discriminativi, 
        # l'algoritmo debba cercare separazioni semplici basate su una singola feature 
        # (assi paralleli) o separazioni più complesse basate su combinazioni di feature (split obliqui).
        #
        # = None (default): L'algoritmo usa decision stump classici (una feature alla volta) 
        # per trovare i pivot.
        #
        # = Integer: Viene passato come parametro `max_oblique_features` alle classi RandomRuleStumpForest
        # o RuleTree, attivando la ricerca di split obliqui che combinano più feature 
        self.pivot_oblique_choice_features = pivot_oblique_choice_features

        self.approximation = approximation

        self.n_estimators = n_estimators
        self.bootstrap = bootstrap
        self.max_samples_approximation = max_samples_approximation

        self.split_subsample_ratio = split_subsample_ratio
        self.split_subsample_min = split_subsample_min

        random.seed(self.random_state)

        self.__X = None
        self.__y = None
        self.labels_ = None
        self.root_ = None
        self.label_encoder_ = None
        self.cat_indexes = None
        self.con_indexes = None
        self.is_categorical_feature = None
        self.__queue = list()
        self.__tree_structure = dict()
        self._node_dict = dict()
        self.__leaf_rule = dict()
        self.rules_to_tree_print_ = None
        self.rules_ = None
        self.rules_s_ = None


    def _make_leaf(self, node: PivotTreeNode):
          nbr_samples = len(node.idx)
          leaf_labels = np.array([node.label] * nbr_samples).astype(int)
          node.samples = nbr_samples
          node.support = nbr_samples / len(self.__X)
          node.is_leaf = True
          self.labels_[node.idx] = leaf_labels

    def find_medoids(self, idxs_iter):
        """
        Identifies the representative medoids (pivots) for each class 
        within a specific data subset.


        For each unique class label present in the subset defined by `idxs_iter`, 
        this method extracts the corresponding sub-matrix from the pre-computed 
        distance matrix. The medoid is identified as the point that minimizes the 
        sum of distances (dissimilarities) to all other points belonging to the 
        same class.

        Parameters
        ----------
        idxs_iter : array_like of int
            A list or array of integers representing the global indices of the 
            data points to be considered in this iteration (the current subset).

        Returns
        -------
        X_meds : ndarray
            The feature vectors corresponding to the identified medoids.
        y_meds : ndarray
            The class labels corresponding to the identified medoids.
        idxs_meds : ndarray
            The original global indices of the identified medoids within the dataset.

        Notes
        -----
        This method relies on `self.distance_matrix` being pre-computed and 
        symmetric. The medoid is determined by finding the index with the 
        minimum row (or column) sum in the class-specific distance sub-matrix.

        Paper
        -----
        A representative pivot is an instance that maximizes the similarity with 
        all the other instances described by the same node and belonging to the 
        same class.
        """
        # print(idxs_iter)

        idxs_iter = np.asarray(idxs_iter)

        y_curr = self.__y[idxs_iter]

        # Raccolgo solo gli indici dei medoid migliori
        meds_idxs = []

        for class_label in np.unique(y_curr):

            mask = (y_curr == class_label)

            idxs_class_global = idxs_iter[mask]

            # @matrix_explanation
            # Forma: (num_campioni_classe, num_campioni_classe) — matrice QUADRATA simmetrica.
            # Righe: campioni della classe corrente (indici globali: idxs_class_global).
            # Colonne: gli stessi campioni della classe corrente.
            # Cella [i,j]: distanza tra il campione i e il campione j, entrambi appartenenti alla stessa classe.
            # Scopo: trovare il medoide, ovvero il punto che minimizza la somma delle distanze
            #        verso tutti gli altri punti della stessa classe (il punto più "centrale").
            class_sub_matrix = self.distance_matrix[idxs_class_global, idxs_class_global]
            # Find index that minimize the distance in idxs_class_global (the medoid)
            local_min_idx = np.argmin(class_sub_matrix.sum())  

            best_prot_idx = idxs_class_global[local_min_idx]

            # Cumulo solo gli indici
            meds_idxs.append(best_prot_idx)

        meds_idxs = np.array(meds_idxs)

        # Dagli indici ritorno __X e __y
        return self.__X[meds_idxs], self.__y[meds_idxs], meds_idxs

    def fit(self, X, y):

        self.__X = X
        self.__y = y

        if self.distance_matrix is None:
            self.distance_matrix = LazyPairwiseDistance(self.__X, metric=self.pairwise_metric)
        else: pass

        n_idx, n_features = X.shape
        idx = np.arange(n_idx)

        self.labels_ = -1 * np.ones(n_idx).astype(int)

        node_id = 0
        majority_class = st.mode(self.__y)
        root_node = PivotTreeNode(idx, node_id, majority_class, parent_id=-1) ##########
        self._node_dict[root_node.node_id] = root_node

        self.__queue.append((idx, 0, root_node))

        nbr_curr_nodes = 0

        # Non essendoci più prepare_data, tutte le feature sono continue
        self.is_categorical_feature = np.zeros(n_features, dtype=bool) 
        self.con_indexes = np.arange(n_features)
        self.cat_indexes = np.array([])

        while len(self.__queue) > 0:
            # check on the numbers of nodes
            idx_iter, node_depth, node = self.__queue.pop(0)
            nbr_samples = len(idx_iter)

            if self._should_stop(idx_iter, nbr_curr_nodes, node_depth):
                self._make_leaf(node)
                nbr_curr_nodes += 1
                continue

            # --- Selezione modello -----
            clf = self._get_selected_model()

            # --- Selezione pivots RAPPRESENTATIVI (medoids) -----
            X_medoids, y_medoids, idxs_medoids = self.find_medoids(idx_iter)
            node.set_descriptive_pivots(X_medoids, y_medoids, idxs_medoids)
            
            # --- Selezione pivots DISCRIMINATIVI  ---------------
            X_prots, y_prots, idxs_pivots = self.choose_pivot_fast(idx_iter, self.random_state)
            if len(X_prots) == 0 and len(X_medoids) == 0:
              self._make_leaf(node)
              nbr_curr_nodes +=1
              continue

            node.set_discriminatve_pivots(X_prots, y_prots, idxs_pivots)

            all_type_pivots = (np.concatenate([idxs_pivots, idxs_medoids])).astype(int)

            # ── Fit dello split ──
            #
            # _fit_node_split(clf, idx_iter, all_type_pivots, nbr_samples)
            # ├── se subsampling attivo → _fit_split_subsampled(...)
            # │   ├── 1: campionamento stratificato
            # │   ├── 2: fit stump su sotto-campione (s×P distanze)
            # │   ├── _try_oblique_split(...)
            # │   └── 3: applica a tutti (N×1 distanze)
            # │
            # └── altrimenti → _fit_split_full(...)
            #     ├── fit stump su tutti (N×P distanze)
            #     ├── _try_oblique_split(...)
            #     └── apply labels
            # ─────────────────────────────────────────────────────────────
            clf, labels, is_oblique = self._fit_node_split(
                clf, idx_iter, all_type_pivots, nbr_samples
            )

            # ── Check unicità split ──
            if len(np.unique(labels)) == 1:
                print('Unique labels found')
                self._make_leaf(node)
                nbr_curr_nodes += 1
                continue

            idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]

            idx_all_l = idx_iter[idx_l]
            idx_all_r = idx_iter[idx_r]

            label_l = st.mode(self.__y[idx_all_l])
            label_r = st.mode(self.__y[idx_all_r])

            node_id += 1
            if not is_oblique:
                impurity_l = clf.tree_.impurity[1]
            else:
                impurity_l = clf.oblq_clf.tree_.impurity[1]

            node_l = PivotTreeNode(idx=idx_all_l, node_id=node_id, label=label_l,
                                  parent_id=node.node_id, impurity=impurity_l,
                                  ) ###

            node_id += 1
            if not is_oblique:
                impurity_r = clf.tree_.impurity[2]
            else:
                impurity_r = clf.oblq_clf.tree_.impurity[2]

            node_r = PivotTreeNode(idx=idx_all_r, node_id=node_id, label=label_r,
                                  parent_id=node.node_id, impurity=impurity_r,
                                  )  ###
            node.clf = clf


            node.node_l = node_l
            node.node_r = node_r


            if not is_oblique:
                node.impurity = clf.tree_.impurity[0]
            else:
                node.impurity = clf.oblq_clf.tree_.impurity[0]
            node.is_oblique = is_oblique

            self.__tree_structure[node.node_id] = (node_l.node_id, node_r.node_id)
            self._node_dict[node_l.node_id] = node_l
            self._node_dict[node_r.node_id] = node_r

            self.__queue.append((idx_all_l, node_depth + 1, node_l))
            self.__queue.append((idx_all_r, node_depth + 1, node_r))


        print(self.distance_matrix.get_usage_stats())

        if self.prune_tree:
            self._prune_tree()

        self.root_ = root_node

        self.label_encoder_ = LabelEncoder()
        if self.model_type == 'clf':
            self.labels_ = self.label_encoder_.fit_transform(self.labels_)

        if len(self._node_dict) > 1:
            self.rules_to_tree_print_ = self._get_rules_to_print_tree()
            self.rules_ = self._get_rules()
            self.rules_ = self._compact_rules()
            self.rules_s_ = self._rules2str()


    def choose_pivot_fast_obsoleta(self, idx_iter, random_state):
        """
        Identifies the descriptive (pivots) for each class 
        within a specific data subset.

        Parameters
        ----------
        idxs_iter : array_like of int
            A list or array of integers representing the global indices of the 
            data points to be considered in this iteration (the current subset).

        Paper
        -----
        discriminative pivot is an instance such that it maximizes the impurity gain 
        when partitioning w.r.t. the similarity with p−.
        """
        pass

        # X_pivots, y_pivots, idxs_pivots = [], [], []
        #
        # y_curr = self.__y[idx_iter] # current node samples
        #
        # for class_label in set(y_curr):
        #     mask = (y_curr == class_label)
        #
        #     idxs_candidate_pivots = np.array(idx_iter)[mask]  # get indexs of same class elements considering `idx_iter`
        #
        #     # @matrix_explanation (choose_pivot_fast)
        #     # Forma: (num_campioni_nodo, num_campioni_classe_corrente) — matrice RETTANGOLARE.
        #     # Righe: tutti i campioni nel nodo corrente (idx_iter, tutte le classi).
        #     # Colonne: solo i campioni della classe 'class_label' (idxs_candidate_pivots, i candidati pivot).
        #     # Cella [i,j]: distanza tra il campione i (qualsiasi classe) e il candidato pivot j (classe corrente).
        #     # Scopo: viene passata a un decision stump che sceglie la COLONNA (= candidato pivot)
        #     sub_matrix_class = self.distance_matrix[idx_iter , idxs_candidate_pivots]
        #
        #     print(f"  [choose_pivot_fast] class={class_label}, sub_matrix_class shape={sub_matrix_class.shape}")
        #
        #     force_axis = False
        #     self.pivot_oblique_choice_features = False
        #     if self.pivot_oblique_choice_features:
        #         # --------- Decido di effettuare tagli (potenzialmente) Obliqui ------------------------
        #
        #         if self.approximation and (len(idx_iter) > self.max_samples_approximation):
        #             print(f"    [DEBUG] Oblique forest for class={class_label}: matrix {sub_matrix_class.shape}, discretize={self.discretize}")
        #             _t0 = time.time()
        #
        #             forest_obl = RandomRuleStumpForest(max_depth = 1, n_estimators = self.n_estimators, random_state = random_state,
        #                                 max_features = math.ceil(math.sqrt(sub_matrix_class.shape[1])), 
        #                                 bootstrap = self.bootstrap,
        #                                 max_oblique_features = self.pivot_oblique_choice_features,
        #                                 allow_oblique_splits = True, 
        #                                 force_oblique_splits = True, 
        #                                 prune_tree = False,
        #                                 discretize=self.discretize
        #                         )
        #             forest_obl.fit(sub_matrix_class, y_curr)
        #             print(f"    [DEBUG] Oblique forest for class={class_label} took {time.time()-_t0:.2f}s")
        #
        #             model_obl, best_random_columns_selected = forest_obl.best_estimator_, forest_obl.best_random_columns_
        #             olq_root_node = model_obl._node_dict[0]
        #
        #             idxs_candidate_pivots = idxs_candidate_pivots[best_random_columns_selected]
        #             # @matrix_explanation (ricalcolo post-approssimazione obliqua)
        #             # Stessa struttura della sub_matrix_class originale, ma con idxs_candidate_pivots
        #             # ristretto al sottoinsieme di colonne selezionato dalla RandomRuleStumpForest.
        #             # Forma: (num_campioni_nodo, num_colonne_selezionate) — matrice RETTANGOLARE ridotta.
        #             sub_matrix_class = self.distance_matrix[idx_iter , idxs_candidate_pivots]
        #
        #         else:
        #             print("SHYSG")
        #             model_obl = RuleTree(max_depth=1, 
        #                                 max_oblique_features = self.pivot_oblique_choice_features, 
        #                                 random_state = random_state,
        #                                 allow_oblique_splits = True, 
        #                                 force_oblique_splits = True,
        #                                 prune_tree = True,
        #                         )
        #             model_obl.fit(sub_matrix_class, y_curr) #if no variance, this will be a decision tree split
        #
        #             olq_root_node = model_obl._node_dict[0]
        #
        #         if olq_root_node.is_oblique == True:
        #             model = model_obl
        #         else: force_axis = True
        #
        #
        #     if (self.pivot_oblique_choice_features is None) or (force_axis == True):
        #         # --------- Decido di effettuare tagli NON Obliqui ------------------------
        #         print("Tagli NON Obliqui")
        #
        #
        #         if self.approximation and (len(idx_iter) > self.max_samples_approximation):
        #             print(f"    [DEBUG] Axis forest for class={class_label}: matrix {sub_matrix_class.shape}, discretize={self.discretize}")
        #             _t0 = time.time()
        #
        #             forest_axis = RandomRuleStumpForest(max_depth = 1, n_estimators = self.n_estimators, random_state = random_state,
        #                                 max_features = math.ceil(math.sqrt(sub_matrix_class.shape[1])), bootstrap = self.bootstrap,
        #                                 max_oblique_features = self.pivot_oblique_choice_features,
        #                                 allow_oblique_splits = False, force_oblique_splits = False, prune_tree = False,
        #                                 discretize = self.discretize)
        #
        #             forest_axis.fit(sub_matrix_class, y_curr)
        #             print(f"    [DEBUG] Axis forest for class={class_label} took {time.time()-_t0:.2f}s")
        #             model_axis, best_random_columns_selected = forest_axis.best_estimator_, forest_axis.best_random_columns_
        #             model = model_axis
        #
        #             idxs_candidate_pivots = idxs_candidate_pivots[best_random_columns_selected]
        #             # @matrix_explanation (ricalcolo post-approssimazione assi paralleli)
        #             # Stessa struttura della sub_matrix_class originale, ma con idxs_candidate_pivots
        #             # ristretto al sottoinsieme di colonne selezionato dalla RandomRuleStumpForest.
        #             # Forma: (num_campioni_nodo, num_colonne_selezionate) — matrice RETTANGOLARE ridotta.
        #             sub_matrix_class = self.distance_matrix[idx_iter , idxs_candidate_pivots]
        #
        #         else:
        #
        #             model_axis = RuleTree(max_depth=1, random_state = random_state,
        #                         allow_oblique_splits = False, force_oblique_splits = False,
        #                         max_oblique_features = self.pivot_oblique_choice_features, prune_tree = True,
        #                         # discretize = self.discretize
        #                 )
        #
        #             model = model_axis
        #
        #     # if model == None:
        #         # print('No classifier defined for class from approximation process', class_label)
        #         # continue
        #
        #     # model.fit(sub_matrix_class, y_curr)
        #
        #     root_node = model._node_dict[0] # get root node of the decision stump
        #     clf = root_node.clf #get classifier stump associated to root node
        #
        #     if clf == None:
        #         print('No classifier defined for class', class_label)
        #         continue
        #
        #     if not root_node.is_oblique:
        #         feat = clf.tree_.feature[0]
        #         X_prot, y_prot = self.__X[idxs_candidate_pivots[feat]], self.__y[idxs_candidate_pivots[feat]]
        #
        #         X_pivots.append(np.array([X_prot]))
        #         y_pivots.append(np.array([y_prot]))
        #         idxs_pivots.append(np.array([idxs_candidate_pivots[feat]]))
        #
        #     else:
        #         # pca_feat = clf.oblq_clf.tree_.feature[0]
        #         feat_list = np.where(clf.u_weights != 0)[0].tolist()
        #
        #         # coef = clf.householder_matrix[:, pca_feat][feat_list].tolist()
        #
        #         X_prot, y_prot = self.__X[idxs_candidate_pivots[feat_list]], self.__y[idxs_candidate_pivots[feat_list]]
        #
        #         X_pivots.append(X_prot)
        #         y_pivots.append(y_prot)
        #         idxs_pivots.append(idxs_candidate_pivots[feat_list])
        #
        # if len(X_pivots) == 0: # if no pivots extracted
        #     return X_pivots, y_pivots, idxs_pivots
        #
        # return np.concatenate(X_pivots), np.concatenate(y_pivots), np.concatenate(idxs_pivots)

    def choose_pivot_fast(self, idx_iter, random_state):
        """
        Identifies the descriptive (pivots) for each class 
        within a specific data subset.

        Parameters
        ----------
        idx_iter : array_like of int
            A list or array of integers representing the global indices of the 
            data points to be considered in this iteration (the current subset).

        Paper
        -----
        discriminative pivot is an instance such that it maximizes the impurity gain 
        when partitioning w.r.t. the similarity with p−.
        """

        X_pivots, y_pivots, idxs_pivots = [], [], []
        y_curr = self.__y[idx_iter] # campioni del nodo corrente

        for class_label in set(y_curr):
            mask = (y_curr == class_label)
            idxs_candidate_pivots = np.array(idx_iter)[mask] 

            # Creazione della sottomatrice distanze
            if isinstance(self.distance_matrix, AbstractPairwiseDistance):
                sub_matrix_class = DistanceMatrixView(self.distance_matrix, idx_iter, idxs_candidate_pivots)
            else:
                sub_matrix_class = self.distance_matrix[idx_iter, idxs_candidate_pivots]

            # print(f"  [choose_pivot_fast] class={class_label}, sub_matrix_class shape={sub_matrix_class.shape}")

            model = None
            force_axis = False
            
            # --- FIX: Valutazione sicura della variabile
            use_oblique = bool(self.pivot_oblique_choice_features)

            if use_oblique:
                # =====================================================================
                # OPZIONE A: TENTATIVO DI TAGLIO OBLIQUO
                # =====================================================================
                if self.approximation and (len(idx_iter) > self.max_samples_approximation):
                    # print(f"    [DEBUG] Oblique forest for class={class_label}: matrix {sub_matrix_class.shape}, discretize={self.discretize}")
                    _t0 = time.time()

                    forest_obl = RandomRuleStumpForest(
                        max_depth=1, 
                        n_estimators=self.n_estimators, 
                        random_state=random_state,
                        max_features=math.ceil(math.sqrt(sub_matrix_class.shape[1])), 
                        bootstrap=self.bootstrap,
                        max_oblique_features=self.pivot_oblique_choice_features,
                        allow_oblique_splits=True, 
                        force_oblique_splits=True, 
                        prune_tree=False,
                        discretize=self.discretize
                    )
                    forest_obl.fit(sub_matrix_class, y_curr)
                    # print(f"    [DEBUG] Oblique forest for class={class_label} took {time.time()-_t0:.2f}s")

                    model_obl = forest_obl.best_estimator_

                    # Nessun estimatore valido trovato (tutti impurity < 0): fallback ad asse parallelo
                    if forest_obl.best_random_columns_ is None:
                        force_axis = True
                    else:
                        best_random_columns_selected = np.atleast_1d(forest_obl.best_random_columns_).astype(int)
                        # Ricalcolo indici e matrice ridotta in base alle feature selezionate dal forest
                        idxs_candidate_pivots = idxs_candidate_pivots[best_random_columns_selected]
                        if isinstance(self.distance_matrix, AbstractPairwiseDistance):
                            sub_matrix_class = DistanceMatrixView(self.distance_matrix, idx_iter, idxs_candidate_pivots)
                        else:
                            sub_matrix_class = self.distance_matrix[idx_iter, idxs_candidate_pivots]
                
                else:
                    # print("    [DEBUG] Standard Oblique Tree")
                    model_obl = RuleTree(
                        max_depth=1, 
                        max_oblique_features=self.pivot_oblique_choice_features, 
                        random_state=random_state,
                        allow_oblique_splits=True, 
                        force_oblique_splits=True,
                        prune_tree=True,
                    )
                    model_obl.fit(sub_matrix_class, y_curr) 

                # Controllo se l'albero è riuscito effettivamente a fare uno split obliquo
                if model_obl is not None:
                    olq_root_node = model_obl._node_dict[0]
                    if olq_root_node.is_oblique:
                        model = model_obl
                    else:
                        force_axis = True  # Fallback: volevamo obliquo, ma usiamo l'asse parallelo


            if not use_oblique or force_axis:
                # =====================================================================
                # OPZIONE B: TAGLIO AD ASSE PARALLELO (Standard o di Fallback)
                # =====================================================================
                # print("    [DEBUG] Tagli NON Obliqui (Asse Parallelo)")

                if self.approximation and (len(idx_iter) > self.max_samples_approximation):
                    # print(f"    [DEBUG] Axis forest for class={class_label}: matrix {sub_matrix_class.shape}, discretize={self.discretize}")
                    _t0 = time.time()
            
                    forest_axis = RandomRuleStumpForest(
                        max_depth=1, 
                        n_estimators=self.n_estimators, 
                        random_state=random_state,
                        max_features=math.ceil(math.sqrt(sub_matrix_class.shape[1])), 
                        bootstrap=self.bootstrap,
                        max_oblique_features=self.pivot_oblique_choice_features,
                        allow_oblique_splits=False, 
                        force_oblique_splits=False, 
                        prune_tree=False,
                        discretize=self.discretize
                    )
                    forest_axis.fit(sub_matrix_class, y_curr)
                    # print(f"    [DEBUG] Axis forest for class={class_label} took {time.time()-_t0:.2f}s")
                    
                    model = forest_axis.best_estimator_

                    # Nessun estimatore valido trovato: salta questa classe
                    if forest_axis.best_random_columns_ is None:
                        continue

                    best_random_columns_selected = forest_axis.best_random_columns_
                    # Ricalcolo indici e matrice ridotta
                    idxs_candidate_pivots = idxs_candidate_pivots[best_random_columns_selected]
                    if isinstance(self.distance_matrix, AbstractPairwiseDistance):
                        sub_matrix_class = DistanceMatrixView(self.distance_matrix, idx_iter, idxs_candidate_pivots)
                    else:
                        sub_matrix_class = self.distance_matrix[idx_iter, idxs_candidate_pivots]

                else:
                    model_axis = RuleTree(
                        max_depth=1, 
                        random_state=random_state,
                        allow_oblique_splits=False, 
                        force_oblique_splits=False,
                        max_oblique_features=self.pivot_oblique_choice_features, 
                        prune_tree=True,
                    )
                    # --- FIX: Questo fit prima era commentato in fondo e non veniva eseguito! ---
                    model_axis.fit(sub_matrix_class, y_curr) 
                    model = model_axis

            # =====================================================================
            # ESTRAZIONE DEI PIVOT
            # =====================================================================
            if model is None:
                print(f'Nessun modello definito per la classe {class_label}')
                continue

            root_node = model._node_dict[0]
            clf = root_node.clf 

            if clf is None:
                print(f'Nessun classificatore associato al nodo radice per la classe {class_label}')
                continue

            if not root_node.is_oblique:
                feat = clf.tree_.feature[0]
                # Estraiamo il pivot usando la feature vincente
                X_prot = self.__X[idxs_candidate_pivots[feat]]
                y_prot = self.__y[idxs_candidate_pivots[feat]]
            
                X_pivots.append(np.array([X_prot]))
                y_pivots.append(np.array([y_prot]))
                idxs_pivots.append(np.array([idxs_candidate_pivots[feat]]))

            else:
                # Per split obliqui, prendiamo tutte le feature coinvolte (pesi != 0)
                feat_list = np.where(clf.u_weights != 0)[0].tolist()

                X_prot = self.__X[idxs_candidate_pivots[feat_list]]
                y_prot = self.__y[idxs_candidate_pivots[feat_list]]
                
                X_pivots.append(X_prot)
                y_pivots.append(y_prot)
                idxs_pivots.append(idxs_candidate_pivots[feat_list])

        # Ritorno dei risultati (gestione liste vuote inclusa)
        if len(X_pivots) == 0: 
            return X_pivots, y_pivots, idxs_pivots

        return np.concatenate(X_pivots), np.concatenate(y_pivots), np.concatenate(idxs_pivots)




    def _get_selected_model(self):
        """
        Select the required model base in self.model_type parameter 
        """
        if self.model_type == 'clf':
            return DecisionTreeClassifier(
                max_depth=1,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state,
            )
        elif self.model_type == 'reg':
            return DecisionTreeRegressor(
                max_depth=1,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state,
            )
        else: raise Exception('Unknown model %s' % self.model_type)

    def _fit_node_split(self, clf, idx_iter, all_type_pivots, nbr_samples):
        """Fitta lo stump per trovare lo split del nodo corrente.

        Se split_subsample_ratio e' attivo e il nodo e' abbastanza grande,
        usa il Subsampled Split Finding:
          1. Campiona stratificato s << N punti
          2. Fitta lo stump su s punti (costo: s x P distanze)
          3. Estrae feature/threshold dallo stump
          4. Applica la soglia a TUTTI gli N punti (costo: N x 1 distanze)

        Costo totale: s x P + N x 1  vs  N x P  senza subsampling.

        :param clf:              Classificatore (DecisionTreeClassifier, max_depth=1)
        :param idx_iter:         Indici globali dei campioni nel nodo, shape (N,)
        :param all_type_pivots:  Indici globali dei pivot (disc. + medoidi)
        :param nbr_samples:      len(idx_iter)

        :return: (clf, labels, is_oblique)
                 - clf:         Classificatore fittato (stump o obliquo)
                 - labels:      Array di assegnazione (1=sx, 2=dx), shape (N,)
                 - is_oblique:  True se lo split obliquo ha vinto
        """
        use_subsampling = (
            self.split_subsample_ratio is not None
            and nbr_samples > self.split_subsample_min
        )

        if use_subsampling:
            clf, labels, is_oblique = self._fit_split_subsampled(
                clf, idx_iter, all_type_pivots, nbr_samples
            )
        else:
            clf, labels, is_oblique = self._fit_split_full(
                clf, idx_iter, all_type_pivots, nbr_samples
            )

        return clf, labels, is_oblique

    def _fit_split_full(self, clf, idx_iter, all_type_pivots, nbr_samples):
        """Percorso standard: fitta lo stump su TUTTI i campioni del nodo.

        Costo: N x P distanze.
        """
        X_reduced = self.distance_matrix[idx_iter, all_type_pivots]
        clf.fit(X_reduced, self.__y[idx_iter])

        is_oblique, clf = self._try_oblique_split(clf, X_reduced, nbr_samples)

        labels = clf.apply(X_reduced)
        return clf, labels, is_oblique

    def _fit_split_subsampled(self, clf, idx_iter, all_type_pivots, nbr_samples):
        """Subsampled Split Finding: fitta su un sotto-campione, applica a tutti.

        Fasi:
          1. Campionamento stratificato di s punti
          2. Fit dello stump su s punti (s x P distanze)
          3. Applicazione a tutti gli N punti (N x 1 distanze per il pivot scelto)
        """
        # Costo totale: s x P + N x 1  (vs N x P senza subsampling).

        # ── Fase 1: Sotto-campione stratificato ──
        s = max(
            self.min_samples_split * 2,
            int(nbr_samples * self.split_subsample_ratio)
        )
        s = min(s, nbr_samples)

        y_node = self.__y[idx_iter]
        rng = np.random.RandomState(self.random_state)

        sub_mask = np.zeros(nbr_samples, dtype=bool)

        for cls in np.unique(y_node):
            cls_idxs = np.where(y_node == cls)[0]
            n_cls = max(1, int(len(cls_idxs) * s / nbr_samples))
            n_cls = min(n_cls, len(cls_idxs))
            chosen = rng.choice(cls_idxs, size=n_cls, replace=False)
            sub_mask[chosen] = True

        idx_sub = idx_iter[sub_mask]

        # ── Fase 2: Fit stump sul sotto-campione ──
        X_reduced_sub = self.distance_matrix[idx_sub, all_type_pivots]
        clf.fit(X_reduced_sub, self.__y[idx_sub])

        is_oblique, clf = self._try_oblique_split(clf, X_reduced_sub, len(idx_sub))

        # ── Fase 3: Applica a tutti gli N punti ──
        if not is_oblique:
            split_feature = clf.tree_.feature[0]
            threshold = clf.tree_.threshold[0]
            split_pivot_idx = all_type_pivots[split_feature]

            # UNA sola colonna: N x 1 distanze (anziche' N x P)
            d_col = self.distance_matrix[idx_iter, [split_pivot_idx]].ravel()
            labels = np.where(d_col <= threshold, 1, 2).astype(int)
        else:
            # Obliquo: serve la matrice completa per la trasformazione
            X_reduced_full = self.distance_matrix[idx_iter, all_type_pivots]
            labels = clf.apply(X_reduced_full)

        return clf, labels, is_oblique

    def _try_oblique_split(self, clf, X_reduced, n_samples):
        """Confronta lo split axis-aligned con uno obliquo, restituisce il migliore.

        :param clf:       Stump axis-aligned gia' fittato
        :param X_reduced: Matrice distanze su cui valutare
        :param n_samples: Numero di campioni
        :return: (is_oblique, best_clf)
        """
        is_oblique = False
        if not self.allow_oblique_splits:
            return is_oblique, clf

        olq_clf = ObliqueHouseHolderSplit(
            max_oblique_features=self.max_oblique_features,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )
        if olq_clf.oblq_clf is None:
            return is_oblique, clf

        labels_ap = clf.apply(X_reduced)
        labels_ob = olq_clf.apply(X_reduced)

        vals, counts = np.unique(labels_ap, return_counts=True)
        impurity_ap = np.inf if len(vals) == 1 else (
            counts[0] / n_samples * clf.tree_.impurity[1] +
            counts[1] / n_samples * clf.tree_.impurity[2])

        vals, counts = np.unique(labels_ob, return_counts=True)
        impurity_ob = np.inf if len(vals) == 1 else (
            counts[0] / n_samples * olq_clf.oblq_clf.tree_.impurity[1] +
            counts[1] / n_samples * olq_clf.oblq_clf.tree_.impurity[2])

        if self.force_oblique_splits or impurity_ob < impurity_ap:
            clf = olq_clf
            is_oblique = True

        return is_oblique, clf

    def _should_stop(self, idx_iter, nbr_curr_nodes, node_depth):
        """
        Check se il nodo corrente deve diventare una foglia.

        Condizioni di arresto
        1. **Purezza**: Se tutti i campioni appartengono alla stessa classe.
        2. **Risorse**: Se aggiungere nuovi nodi supererebbe il numero massimo consentito (max_nbr_nodes).
        3. **Dimensione**: Se il numero di campioni nel nodo è inferiore al minimo richiesto per uno split (min_samples_split).
        4. **Profondità**: Se la profondità attuale ha raggiunto o superato la massima consentita (max_depth).

        Return
        -------
            bool: True se il nodo deve diventare una foglia, False altrimenti.
        """
        nbr_samples = len(idx_iter)
        queue_len = len(self.__queue)

        # 1. Purezza
        if len(np.unique(self.__y[idx_iter])) == 1:
            return True

        # 2,3,4. Constraints Check
        if (nbr_curr_nodes + queue_len + 1) >= self.max_nbr_nodes \
                or nbr_samples < self.min_samples_split \
                or node_depth >= self.max_depth:
            return True
        return False

    def predict(self, X, get_leaf=False, get_rule=False):

        idx = np.arange(X.shape[0])

        # Creo una matrice di distanza/similarità per i dati di test
        # con la STESSA parametrizzazione usata in fase di training.
        # Per Nystrom: riusa gli stessi landmarks → stesso spazio kernel.
        # Per Lazy/Naive: stessa metrica.
        predict_distance_matrix = self.distance_matrix.for_new_data(X)

        labels, leaves = self._predict(X, idx, self.root_, predict_distance_matrix)

        if self.model_type == 'clf':
            labels = self.label_encoder_.transform(labels)

        if get_leaf and get_rule:

            rules = list()
            for leaf_id in leaves:
                rules.append(self.rules_s_[leaf_id])
            rules = np.array(rules)
            return labels, leaves, rules

        if get_rule:

            rules = list()
            for leaf_id in leaves:
                rules.append(self.rules_s_[leaf_id])
            rules = np.array(rules)
            return labels, rules

        if get_leaf:
            return labels, leaves

        return labels

    def _predict(self, X, idx_iter, node, predict_distance_matrix):

        if node.is_leaf:
            n_samples = len(idx_iter)
            labels = np.full(n_samples, node.label)
            leaves = np.full(n_samples, node.node_id, dtype=int)
            return labels, leaves

        else:

            # Calcolo le distanze tra i campioni di test e i pivot del nodo
            # usando la STESSA strategia del training (euclidea, kernel, ecc.)
            overall_pivots = node.get_overall_pivots()

            X_reduced = predict_distance_matrix.pairwise_to(
                X[idx_iter], 
                overall_pivots
            )

            # Recupero il classificatore (Decision Stump) allenato sui pivot del nodo corrente
            # → applico a X_reduced
            labels = node.clf.apply(X_reduced)
            leaves = np.zeros(len(labels), dtype=int)

            mask_l = labels == 1
            mask_r = labels == 2

            idx_all_l = idx_iter[mask_l]
            idx_all_r = idx_iter[mask_r]

            if len(idx_all_l) > 0:
                labels_l, leaves_l = self._predict(X, idx_all_l, node.node_l, predict_distance_matrix)
                labels[mask_l] = labels_l
                leaves[mask_l] = leaves_l

            if len(idx_all_r) > 0:
                labels_r, leaves_r = self._predict(X, idx_all_r, node.node_r, predict_distance_matrix)
                labels[mask_r] = labels_r
                leaves[mask_r] = leaves_r

            return labels, leaves


    def _prune_tree(self):

         while True:

             tree_pruned = False
             nodes_to_remove = list()
             for node_id in self.__tree_structure:
                 node_l, node_r = self.__tree_structure[node_id]
                 if self._node_dict[node_l].is_leaf and self._node_dict[node_r].is_leaf and self._node_dict[node_l].label == \
                         self._node_dict[node_r].label:
                     self._make_leaf(self._node_dict[node_id])
                     del self._node_dict[node_l]
                     del self._node_dict[node_r]
                     self._node_dict[node_id].node_l = None
                     self._node_dict[node_id].node_r = None
                     nodes_to_remove.append(node_id)
                     tree_pruned = True

             if not tree_pruned:
                 break

             for node_id in nodes_to_remove:
                 del self.__tree_structure[node_id]

    def _get_rules(self):

        for node_id in self._node_dict:

            node = self._node_dict[node_id]
            if not node.is_leaf:
                continue

            label = node.label
            if self.model_type == 'clf':
                label = self.label_encoder_.transform([node.label])[0]

            rule = [(label,)]

            past_node_id = node_id
            next_node_id = node.parent_id
            next_node = self._node_dict[next_node_id]

            while True:

                clf = next_node.clf
                idxs_pivots = np.concatenate([next_node.discriminative_pivot_indexes, next_node.descriptive_pivot_indexes])
                name_temp = 'node_id: ' + str(next_node.node_id) + '  '

               
                if not next_node.is_oblique:
                    feat = clf.tree_.feature[0] #find index feature
                    thr = clf.tree_.threshold[0]
                    cat = feat in self.cat_indexes
                    coef = None

                    feat = idxs_pivots[feat]   #find index corresponding to feature

                    if feat in next_node.discriminative_pivot_indexes:
                      feat = name_temp + 'pivot: ' + str(feat)
                    if feat in next_node.descriptive_pivot_indexes:
                      feat = name_temp + 'medoid: ' + str(feat)

                    

                    next_node.pivot_used = [feat]  #we specify the pivot used for the split

                else:
                    pca_feat = clf.oblq_clf.tree_.feature[0]
                    thr = clf.oblq_clf.tree_.threshold[0]
                    feat = np.where(clf.u_weights != 0)[0].tolist() #find index features
                    coef = clf.householder_matrix[:, pca_feat][feat].tolist()
                    feat = [idxs_pivots[id] for id in feat] #find index corresponding to features

                    feat = [name_temp + 'pivot: ' + str(f) if (f in next_node.discriminative_pivot_indexes)
                    else name_temp + 'medoid: ' + str(f) for f in feat]
                    cat = False

                    next_node.pivot_used = [feat] #we specify the pivots used for the split


                if next_node.node_l.node_id == past_node_id:
                    symb = '<=' if not cat else '='
                else:
                    symb = '>' if not cat else '!='

                cond = (feat, symb, thr, cat, next_node.is_oblique, coef)

                rule.insert(0, cond)
                past_node_id = next_node_id
                next_node_id = next_node.parent_id
                self.__leaf_rule[node_id] = rule

                if next_node_id == -1:
                    break
                next_node = self._node_dict[next_node_id]


        return self.__leaf_rule

    def _compact_rules(self):
        compact_rules = dict()
        for leaf_id in self.rules_:
            rule = self.rules_[leaf_id]
            compact_rules[leaf_id] = list()
            rule_dict = dict()
            rule_ob_split = list()
            for cond in rule:
                if len(cond) > 1:
                    feat, symb, thr, cat, is_oblique, coef = cond
                    if is_oblique:
                        rule_ob_split.append(cond)
                        continue
                    if (feat, symb) not in rule_dict:
                        rule_dict[(feat, symb)] = list()
                    rule_dict[(feat, symb)].append(cond)

            for k in rule_dict:
                feat, symb = k
                cond_list = rule_dict[(feat, symb)]
                if len(cond_list) == 1:
                    cond = cond_list[0]
                    compact_rules[leaf_id].append(cond)
                else:
                    thr_list = [cond[2] for cond in cond_list]
                    cond = list(rule_dict[k][0])
                    if symb == '<=':
                        cond[2] = min(thr_list)
                    elif symb == '>':
                        cond[2] = max(thr_list)

                    compact_rules[leaf_id].append(tuple(cond))

            for cond in rule_ob_split:
                compact_rules[leaf_id].append(cond)

            compact_rules[leaf_id].append(rule[-1])

        return compact_rules

    def print_tree(self, precision=2, cat_precision=0):
        #nbr_features = self.__X.shape[1]
        rules = self.rules_to_tree_print_
        # print(rules)

        s_rules = ""
        for rule in rules:

            is_rule = rule[0]
            depth = rule[-1]
            ident = "  " * depth
            if is_rule:

                _, feat_list, coef_list, thr, cat, _ = rule
                if len(feat_list) == 1:
                    feat_s = "%s" % feat_list[0]
                else:
                    feat_s = [
                        "%s %s"
                        % (np.round(coef_list[i], precision), feat_list[i])
                        for i in range(len(feat_list))
                    ]
                    feat_s = " + ".join(feat_s)
                if not cat:
                    cond_s = "%s <= %s" % (feat_s, np.round(thr, precision))
                else:
                    cond_s = "%s = %s" % (feat_s, np.round(thr, cat_precision))
                    if cat_precision == 0:
                        cond_s = cond_s.replace(".0", "")
                s = "%s|-+ if %s:" % (ident, cond_s)
            else:
                _, label, samples, support, node_id, _ = rule
                support = np.round(support, precision)
                s = "%s|--> label: %s (%s, %s)" % (ident, label, samples, support)
            s_rules += "%s\n" % s

        return s_rules

    def _rules2str(self):
        self.rules_s_ = dict()

        for leaf_id in self.rules_:
            rule = self.rules_[leaf_id]
            self.rules_s_[leaf_id] = list()
            for cond in rule:

                if len(cond) == 1:
                    cond_s = ('%s' % cond[0])
                else:
                    feat, symb, thr, cat, is_oblique, coef = cond

                    if not is_oblique:
                        feat_s = "%s" % [feat]
                    else:
                        feat_s = [
                            "%s %s"
                            % (np.round(coef[i], self.precision), [feat[i]])
                            for i in range(len(feat))
                        ]
                        feat_s = " + ".join(feat_s)

                    if not cat:
                        cond_s = "%s %s %s" % (feat_s, symb, np.round(thr, self.precision))
                    else:
                        cond_s = "%s %s %s" % (feat_s, symb, np.round(thr, self.cat_precision))
                        if self.cat_precision == 0:
                            cond_s = cond_s.replace(".0", "")
                self.rules_s_[leaf_id].append(cond_s)
            antecedent = ' & '.join(self.rules_s_[leaf_id][:-1])
            consequent = ' --> %s' % self.rules_s_[leaf_id][-1]
            self.rules_s_[leaf_id] = antecedent + consequent
        return self.rules_s_


    def _get_rules_to_print_tree(self):
        idx = np.arange(self.__X.shape[0])
        return self.__get_rules_to_print_tree(idx, self.root_, 0)

    def __get_rules_to_print_tree(self, idx_iter, node: PivotTreeNode, cur_depth):
        rules = list()

        if node.is_leaf:
            label = node.label
            if self.model_type == 'clf':
                label = self.label_encoder_.transform([node.label])[0]
            leaf = (False, label, node.samples, node.support, node.node_id, cur_depth)

            rules.append(leaf)
            return rules

        else:
            clf = node.clf
           
            idxs_pivots = np.concatenate([node.discriminative_pivot_indexes, node.descriptive_pivot_indexes])

            X_prots = node.X_pivot_discriminative #get discriminative pivots
            X_medoids = node.X_pivot_descriptive #get descriptive pivots

            if len(X_prots) == 0:
              overall_pivots = X_medoids
            else:
              overall_pivots = np.concatenate([X_prots, X_medoids])

            name_temp = 'node_id: ' + str(node.node_id) + '  '

            # Usa la stessa strategia di distanza del training
            all_type_pivots = idxs_pivots.astype(int)
            X_reduced = self.distance_matrix[idx_iter, all_type_pivots]

            labels = clf.apply(X_reduced)

            idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]
            idx_all_l = idx_iter[idx_l]
            idx_all_r = idx_iter[idx_r]


            if not node.is_oblique:
                feat = clf.tree_.feature[0]
                thr = clf.tree_.threshold[0]
                cat = feat in self.cat_indexes
                feat = idxs_pivots[feat]

                if feat in node.discriminative_pivot_indexes:
                  feat = name_temp + 'pivot: ' + str(feat)
                if feat in node.descriptive_pivot_indexes:
                  feat = name_temp + 'medoid: ' + str(feat)

                rule = (True, [feat], [1.0], thr, cat, cur_depth)

            else:
                pca_feat = clf.oblq_clf.tree_.feature[0]
                thr = clf.oblq_clf.tree_.threshold[0]
                feat_list = np.where(clf.u_weights != 0)[0].tolist()
                coef = clf.householder_matrix[:, pca_feat][feat_list].tolist()
                # coef = StandardScaler().inverse_transform(coef)

                feat_list = idxs_pivots[feat_list]
                feat_list = [name_temp + 'pivot: ' + str(f) if (f in node.discriminative_pivot_indexes)
                    else name_temp + 'medoid: ' + str(f) for f in feat_list]

                rule = (True, feat_list, coef, thr, False, cur_depth)

            rules.append(rule)
            rules += self.__get_rules_to_print_tree(idx_all_l, node.node_l, cur_depth + 1)
            rules += self.__get_rules_to_print_tree(idx_all_r, node.node_r, cur_depth + 1)
            return rules
