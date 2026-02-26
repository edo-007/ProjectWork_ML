import random
import numpy as np
import statistics as st
from typing import Union

from scipy.linalg import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# from discretization.discretization.discretizer import EntropyMDL, get_interval_distributions
from discretization.discretization import EntropyMDL, get_interval_distributions
from discretization.discretization.discretizer_regression import quantile_binning

class ObliqueHouseHolderSplit:
    def __init__(
        self,
        pca=None,
        max_oblique_features=2,
        min_samples_leaf=3,
        min_samples_split=5,
        tau=1e-4,
        model_type='clf',
        random_state=None,
    ):
        self.pca = pca
        self.max_oblique_features = max_oblique_features
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.tau = tau
        self.model_type = model_type
        self.dominant_ev = None
        self.u_weights = None
        self.householder_matrix = None
        self.oblq_clf = None
        self.random_state = random_state

    def transform(self, X):
        X_house = X.dot(self.householder_matrix)
        return X_house

    def fit(self, X, y):

        n_features = X.shape[1]

        # Trova la dimensione dei dati in cui sono maggiormente allungati
        self.pca = PCA(n_components=1)
        self.pca.fit(X)
        self.dominant_ev = self.pca.components_[0]

        I = np.diag(np.ones(n_features))

        diff_w_means = np.sqrt(((I - self.dominant_ev) ** 2).sum(axis=1))

        if (diff_w_means > self.tau).sum() == 0:
            print("No variance to explain.")
            return 'no_variance'

        idx_max_diff = np.argmax(diff_w_means)
        e_vector = np.zeros(n_features)
        e_vector[idx_max_diff] = 1.0
        self.u_weights = (e_vector - self.dominant_ev) / norm(e_vector - self.dominant_ev)


        if self.max_oblique_features < n_features:
            idx_w = np.argpartition(np.abs(self.u_weights), -self.max_oblique_features)[-self.max_oblique_features:]
            u_weights_new = np.zeros(n_features)
            u_weights_new[idx_w] = self.u_weights[idx_w]
            self.u_weights = u_weights_new

        if (diff_w_means > self.tau).sum() == 0:  ### if no variance to explain (an axis parallel split is sufficient)
                                                  ### keep the original X (do X.dot(I)), so the self.householder_matrix can be I
            self.householder_matrix = I
        else:
            self.householder_matrix = I - 2 * self.u_weights[:, np.newaxis].dot(self.u_weights[:, np.newaxis].T)

        X_house = self.transform(X)

        if self.model_type == 'clf':
            self.oblq_clf = DecisionTreeClassifier(
                max_depth=1,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state,
            )
        elif self.model_type == 'reg':
            self.oblq_clf = DecisionTreeRegressor(
                max_depth=1,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state,
            )
        else:
            raise Exception('Unknown model %s' % self.model_type)
        self.oblq_clf.fit(X_house, y)

    def predict(self, X):
        X_house = self.transform(X)
        return self.oblq_clf.predict(X_house)

    def apply(self, X):
        X_house = self.transform(X)
        return self.oblq_clf.apply(X_house)


# PROBLEMA: può capitare che la feature venga binnizzata e poi dichiarata categorica.
# In questo caso il programma genera dei threshold che non esistono nei dati
# che causa un problema in quanto il confronto è esatto (==)

class RuleTreeNode:

    def __init__(self, idx, node_id, label, parent_id, is_leaf=False, clf=None, node_l=None, node_r=None,
                 samples=None, support=None, impurity=None, is_oblique=None):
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


from sklearn.tree import plot_tree
from matplotlib import pyplot as plt

class RuleTree:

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
            discretize: bool = False,
            precomputed_discretize_cuts: dict = None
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
        self.discretize = discretize
        self.precomputed_discretize_cuts = precomputed_discretize_cuts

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
        self.discretize_cuts_ = None

    def _discretize_X(self, X, y):
        # Discretizza le feature (se non obliquo, solitamente le feature sono singole)
        # Sostituisce i valori continui con il valore rappresentativo del bin.
        # Ritorna X_discretizzato
        X_disc = np.copy(X)

        self.discretize_cuts_ = {}
        for feat in range(X.shape[1]):
            col_vals = X[:, feat]
            
            # Non applichiamo binning fittizio a valori già unici limitati < min_samples
            if len(np.unique(col_vals)) < self.min_samples_split:
                continue
                
            if self.model_type == 'clf':
                # Classificazione: usiamo EntropyMDL
                mdl = EntropyMDL()
                cuts = mdl(col_vals, y)
            else:
                # Regressione: usiamo quantile_binning (5 bins di default qui o a piacere, mettiamo 5 come default)
                # quantile_binning ritorna X_rep, y_mean, counts, bin_edges
                _, _, _, edges = quantile_binning(col_vals, y, n_bins=5)
                cuts = edges[1:-1].tolist() if len(edges) > 2 else []

            if not cuts:
                continue
                
            # Aggiungiamo -inf e +inf per usare digitize
            bins = [-np.inf] + cuts + [np.inf]
            self.discretize_cuts_[feat] = bins
            
            # Rimappiamo i valori nel range
            indices = np.digitize(col_vals, bins) - 1
            
            # Sostituisco i valori originali con la media locale dell'intervallo misurata da digitize 
            # (approssimazione rapida basata sui limiti)
            # Per avere feature numeriche in grado di essere comunque ordinate da decision tree
            # possiamo semplicemente inserire il valore mediano o `indice`. Usare `indice` 
            # preserva l'ordinamento.
            X_disc[:, feat] = indices
            
        return X_disc

    def _apply_discretize_X(self, X):
        X_disc = np.copy(X)
        if self.discretize_cuts_:
            for feat, bins in self.discretize_cuts_.items():
                col_vals = X[:, feat]
                indices = np.digitize(col_vals, bins) - 1
                X_disc[:, feat] = indices
        return X_disc

    # ------------------------------------------------------------------
    # Helper: costruisce un classificatore axis-parallel o regressore
    # ------------------------------------------------------------------
    def _make_base_clf(self):
        """Crea un DecisionTree(Regressor/Classifier) di profondità 1 (axis-parallel) appropriato al tipo di modello."""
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
        else:
            raise Exception('Unknown model %s' % self.model_type)

    # ------------------------------------------------------------------
    # Helper: calcola l'impurità pesata di uno split (axis-parallel)
    # ------------------------------------------------------------------
    def _weighted_impurity(self, clf, labels, nbr_samples):
        """
        Restituisce l'impurità pesata per uno split axis-parallel.
        Ritorna np.inf se lo split non divide effettivamente i campioni.
        """
        vals, counts = np.unique(labels, return_counts=True)
        if len(vals) == 1:
            return np.inf
        impurity_l = clf.tree_.impurity[1]
        impurity_r = clf.tree_.impurity[2]
        return counts[0] / nbr_samples * impurity_l + counts[1] / nbr_samples * impurity_r

    # ------------------------------------------------------------------
    # Helper: calcola l'impurità pesata di uno split obliquo
    # ------------------------------------------------------------------
    def _weighted_impurity_oblique(self, olq_clf, labels_ob, nbr_samples):
        """
        Restituisce l'impurità pesata per uno split obliquo (Householder).
        Ritorna np.inf se lo split non divide effettivamente i campioni.
        """
        vals, counts = np.unique(labels_ob, return_counts=True)
        if len(vals) == 1:
            return np.inf
        impurity_l_ob = olq_clf.oblq_clf.tree_.impurity[1]
        impurity_r_ob = olq_clf.oblq_clf.tree_.impurity[2]
        return counts[0] / nbr_samples * impurity_l_ob + counts[1] / nbr_samples * impurity_r_ob

    # ------------------------------------------------------------------
    # Helper: sceglie tra split axis-parallel e obliquo
    # ------------------------------------------------------------------
    def _choose_best_split(self, clf, labels, idx_iter, nbr_samples):
        """
        Prova lo split obliquo (ObliqueHouseHolderSplit) e lo confronta con
        quello axis-parallel. Restituisce il classificatore migliore e il flag is_oblique.
        """
        olq_clf = ObliqueHouseHolderSplit(
            max_oblique_features=self.max_oblique_features,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )
        olq_fit_result = olq_clf.fit(self.__X[idx_iter], self.__y[idx_iter])

        # Nessuna varianza: lo split obliquo degenera in axis-parallel
        if olq_fit_result == 'no_variance':
            return clf, False

        labels_ob = olq_clf.apply(self.__X[idx_iter])
        impurity_ap = self._weighted_impurity(clf, labels, nbr_samples)
        impurity_ob = self._weighted_impurity_oblique(olq_clf, labels_ob, nbr_samples)

        use_oblique = self.force_oblique_splits or impurity_ob < impurity_ap
        if use_oblique:
            return olq_clf, True

        return clf, False

    # ------------------------------------------------------------------
    # Helper: recupera l'impurità del nodo interno dal classificatore
    # ------------------------------------------------------------------
    def _get_node_impurity(self, clf, is_oblique, child_idx):
        """
        Restituisce l'impurità del nodo indicato da child_idx (0=root, 1=left, 2=right)
        dal classificatore (axis-parallel o obliquo).
        """
        if not is_oblique:
            return clf.tree_.impurity[child_idx]
        else:
            return clf.oblq_clf.tree_.impurity[child_idx]

    # ------------------------------------------------------------------
    # Helper: crea e collega i nodi figlio al nodo corrente
    # ------------------------------------------------------------------
    def _attach_children(self, node, clf, is_oblique, idx_iter, node_id):
        """
        Crea i due nodi figlio (sinistro e destro) e li collega al nodo padre.
        Restituisce il nuovo node_id progressivo e le tuple (idx, node) per i figli.
        """
        labels = clf.apply(self.__X[idx_iter])

        idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]
        idx_all_l = idx_iter[idx_l]
        idx_all_r = idx_iter[idx_r]

        label_l = st.mode(self.__y[idx_all_l])
        label_r = st.mode(self.__y[idx_all_r])

        node_id += 1
        node_l = RuleTreeNode(
            idx=idx_all_l,
            node_id=node_id,
            label=label_l,
            parent_id=node.node_id,
            impurity=self._get_node_impurity(clf, is_oblique, 1),
        )

        node_id += 1
        node_r = RuleTreeNode(
            idx=idx_all_r,
            node_id=node_id,
            label=label_r,
            parent_id=node.node_id,
            impurity=self._get_node_impurity(clf, is_oblique, 2),
        )

        node.clf = clf
        node.node_l = node_l
        node.node_r = node_r
        node.impurity = self._get_node_impurity(clf, is_oblique, 0)
        node.is_oblique = is_oblique

        return node_id, idx_all_l, node_l, idx_all_r, node_r

    # ------------------------------------------------------------------
    # Foglia
    # ------------------------------------------------------------------
    def _make_leaf(self, node: RuleTreeNode):
        nbr_samples = len(node.idx)
        leaf_labels = np.array([node.label] * nbr_samples).astype(int)
        node.samples = nbr_samples
        node.support = nbr_samples / len(self.__X)
        node.is_leaf = True
        self.labels_[node.idx] = leaf_labels

    # ------------------------------------------------------------------
    # fit RuleTree
    # ------------------------------------------------------------------
    def fit(self, X, y):
        if self.feature_names is None:
            self.feature_names = np.array(['feature %s' % i for i in range(X.shape[1])])

        self.__X = X
        self.__y = y

        n_features = X.shape[1]
        n_idx = X.shape[0]
        idx = np.arange(n_idx)

        self.labels_ = -1 * np.ones(n_idx).astype(int)

        node_id = 0
        majority_class = st.mode(self.__y)
        root_node = RuleTreeNode(idx, node_id, majority_class, parent_id=-1)
        self._node_dict[root_node.node_id] = root_node

        self.__queue.append((idx, 0, root_node))

        nbr_curr_nodes = 0

        # Discretizzazione se richiesta dal parametro
        if self.precomputed_discretize_cuts is not None:
            self.discretize_cuts_ = self.precomputed_discretize_cuts
            self.discretize = True
            X = self._apply_discretize_X(X)
        elif self.discretize:
            X = self._discretize_X(X, y)

        self.__X = X

        # Non essendoci più prepare_data, tutte le feature sono continue (contingency o bins). 
        # (Oppure potremmo ricostruire logic per categoricals se fornito, qui base = False per tutte)
        self.is_categorical_feature = np.zeros(n_features, dtype=bool) 
        self.con_indexes = np.arange(n_features)
        self.cat_indexes = np.array([])


        while len(self.__queue) > 0 and nbr_curr_nodes + len(self.__queue) <= self.max_nbr_nodes:
            (idx_iter, node_depth, node) = self.__queue.pop(0)

            # Tutti i campioni appartengono alla stessa classe -> foglia pura
            if len(np.unique(self.__y[idx_iter])) == 1:
                self._make_leaf(node)
                nbr_curr_nodes += 1
                continue

            nbr_samples = len(idx_iter)

            # Limiti raggiunti (nodi, campioni, profondità) -> foglia
            if (nbr_curr_nodes + len(self.__queue) + 1 >= self.max_nbr_nodes
                    or nbr_samples < self.min_samples_split
                    or node_depth >= self.max_depth):
                self._make_leaf(node)
                nbr_curr_nodes += 1
                continue

            # Addestro lo split axis-parallel di base
            clf = self._make_base_clf()
            clf.fit(self.__X[idx_iter], self.__y[idx_iter])
            labels = clf.apply(self.__X[idx_iter])

            # Eventuale confronto con split obliquo
            is_oblique = False
            if self.allow_oblique_splits:
                clf, is_oblique = self._choose_best_split(clf, labels, idx_iter, nbr_samples)

            # Ricalcolo le etichette col classificatore finale scelto
            labels = clf.apply(self.__X[idx_iter])
            _ = clf.predict(self.__X[idx_iter])

            # Caso 3: il classificatore non divide i campioni -> foglia
            if len(np.unique(labels)) == 1:
                self._make_leaf(node)
                nbr_curr_nodes += 1
                continue

            # Creazione dei nodi figlio e aggiornamento delle strutture dati
            node_id, idx_all_l, node_l, idx_all_r, node_r = self._attach_children(
                node, clf, is_oblique, idx_iter, node_id
            )

            self.__tree_structure[node.node_id] = (node_l.node_id, node_r.node_id)
            self._node_dict[node_l.node_id] = node_l
            self._node_dict[node_r.node_id] = node_r

            self.__queue.append((idx_all_l, node_depth + 1, node_l))
            self.__queue.append((idx_all_r, node_depth + 1, node_r))

        if self.prune_tree:
            if self.max_depth > 1:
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

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def predict(self, X, get_leaf=False, get_rule=False):
        if self.discretize and self.discretize_cuts_ is not None:
            X_model = self._apply_discretize_X(X)
        else:
            X_model = X
            
        idx = np.arange(X_model.shape[0])
        labels, leaves = self._predict(X_model, idx, self.root_)
        if self.model_type == 'clf':
            print(labels)
            labels = self.label_encoder_.transform(labels)
            print(labels)

        if get_leaf and get_rule:
            rules = np.array([self.rules_s_[leaf_id] for leaf_id in leaves])
            return labels, leaves, rules

        if get_rule:
            rules = np.array([self.rules_s_[leaf_id] for leaf_id in leaves])
            return labels, rules

        if get_leaf:
            return labels, leaves

        return labels

    def _predict(self, X, idx, node):
        idx_iter = idx

        if node.is_leaf:
            labels = np.array([node.label] * len(idx_iter))
            leaves = np.array([node.node_id] * len(idx_iter)).astype(int)
            return labels, leaves

        else:
            clf = node.clf
            labels = clf.apply(X[idx_iter])
            leaves = np.zeros(len(labels)).astype(int)

            idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]
            idx_all_l = idx_iter[idx_l]
            idx_all_r = idx_iter[idx_r]

            if len(idx_all_l) > 0:
                labels_l, leaves_l = self._predict(X, idx_all_l, node.node_l)
                labels[idx_l] = labels_l
                leaves[idx_l] = leaves_l

            if len(idx_all_r) > 0:
                labels_r, leaves_r = self._predict(X, idx_all_r, node.node_r)
                labels[idx_r] = labels_r
                leaves[idx_r] = leaves_r

            return labels, leaves

    # ------------------------------------------------------------------
    # get_axes2d
    # ------------------------------------------------------------------
    def get_axes2d(self, eps=1, X=None):
        idx = np.arange(self.__X.shape[0])

        if X is None:
            X = self.__X

        return self._get_axes2d(idx, self.root_, eps, X)

    def _get_axes2d(self, idx, node: RuleTreeNode, eps, X):
        idx_iter = idx

        axes2d = list()

        if node.is_leaf:
            return []

        else:
            clf = node.clf
            labels = clf.apply(self.__X[idx_iter])

            idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]
            idx_all_l = idx_iter[idx_l]
            idx_all_r = idx_iter[idx_r]

            x_min, x_max = X[idx_iter][:, 0].min(), X[idx_iter][:, 0].max()
            y_min, y_max = X[idx_iter][:, 1].min(), X[idx_iter][:, 1].max()

            if not node.is_oblique:
                feat = clf.tree_.feature[0]
                thr = clf.tree_.threshold[0]

                if feat == 0:
                    axes = [[thr, thr], [y_min - eps, y_max + eps]]
                else:
                    axes = [[x_min - eps, x_max + eps], [thr, thr]]
            else:
                def line_fun(x):
                    f = clf.oblq_clf.tree_.feature[0]
                    b = clf.oblq_clf.tree_.threshold[0]
                    m = clf.householder_matrix[:, f][0] / clf.householder_matrix[:, f][1]
                    y = b / clf.householder_matrix[:, f][1] - m * x
                    return y

                axes = [
                    [x_min - eps, x_max + eps],
                    [line_fun(x_min - eps), line_fun(x_max + eps)],
                ]

            axes2d.append(axes)

            axes2d += self._get_axes2d(idx_all_l, node.node_l, eps, X)
            axes2d += self._get_axes2d(idx_all_r, node.node_r, eps, X)

            return axes2d

    # ------------------------------------------------------------------
    # _get_rules_to_print_tree
    # ------------------------------------------------------------------
    def _get_rules_to_print_tree(self):
        idx = np.arange(self.__X.shape[0])
        return self.__get_rules_to_print_tree(idx, self.root_, 0)

    def __get_rules_to_print_tree(self, idx_iter, node: RuleTreeNode, cur_depth):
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
            labels = clf.apply(self.__X[idx_iter])

            idx_l, idx_r = np.where(labels == 1)[0], np.where(labels == 2)[0]
            idx_all_l = idx_iter[idx_l]
            idx_all_r = idx_iter[idx_r]

            if not node.is_oblique:
                feat = clf.tree_.feature[0]
                thr = clf.tree_.threshold[0]
                cat = feat in self.cat_indexes
                rule = (True, [feat], [1.0], thr, cat, cur_depth)
            else:
                pca_feat = clf.oblq_clf.tree_.feature[0]
                thr = clf.oblq_clf.tree_.threshold[0]
                feat_list = np.where(clf.u_weights != 0)[0].tolist()
                coef = clf.householder_matrix[:, pca_feat][feat_list].tolist()
                rule = (True, feat_list, coef, thr, False, cur_depth)

            rules.append(rule)
            rules += self.__get_rules_to_print_tree(idx_all_l, node.node_l, cur_depth + 1)
            rules += self.__get_rules_to_print_tree(idx_all_r, node.node_r, cur_depth + 1)
            return rules

    # ------------------------------------------------------------------
    # _prune_tree
    # ------------------------------------------------------------------
    def _prune_tree(self):

        while True:

            tree_pruned = False
            nodes_to_remove = list()
            for node_id in self.__tree_structure:
                node_l, node_r = self.__tree_structure[node_id]
                if (self._node_dict[node_l].is_leaf
                        and self._node_dict[node_r].is_leaf
                        and self._node_dict[node_l].label == self._node_dict[node_r].label):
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

    # ------------------------------------------------------------------
    # _get_rules
    # ------------------------------------------------------------------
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
               
                if not next_node.is_oblique:
                    feat = clf.tree_.feature[0]
                    thr = clf.tree_.threshold[0]
                    cat = feat in self.cat_indexes
                    coef = None
                else:
                    pca_feat = clf.oblq_clf.tree_.feature[0]
                    thr = clf.oblq_clf.tree_.threshold[0]
                    feat = np.where(clf.u_weights != 0)[0].tolist()
                    coef = clf.householder_matrix[:, pca_feat][feat].tolist()
                    cat = False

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

    # ------------------------------------------------------------------
    # _compact_rules
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # _rules2str  helpers
    # ------------------------------------------------------------------
    def _feature_str(self, feat, coef, is_oblique):
        """Restituisce la rappresentazione testuale della feature (o combinazione lineare)."""
        if not is_oblique:
            return "%s" % self.feature_names[feat]
        parts = [
            "%s %s" % (np.round(coef[i], self.precision), self.feature_names[feat[i]])
            for i in range(len(feat))
        ]
        return " + ".join(parts)

    def _threshold_str(self, thr, cat):
        """Restituisce la rappresentazione testuale del threshold (con la precisione corretta)."""
        if not cat:
            return str(np.round(thr, self.precision))
        s = str(np.round(thr, self.cat_precision))
        if self.cat_precision == 0:
            s = s.replace(".0", "")
        return s

    def _cond_str(self, cond):
        """Converte una singola condizione (tupla) nella sua rappresentazione stringa."""
        if len(cond) == 1:
            return '%s' % cond[0]
        feat, symb, thr, cat, is_oblique, coef = cond
        feat_s = self._feature_str(feat, coef, is_oblique)
        thr_s = self._threshold_str(thr, cat)
        return "%s %s %s" % (feat_s, symb, thr_s)

    # ------------------------------------------------------------------
    # _rules2str
    # ------------------------------------------------------------------
    def _rules2str(self):
        self.rules_s_ = dict()

        for leaf_id in self.rules_:
            rule = self.rules_[leaf_id]
            cond_strings = [self._cond_str(cond) for cond in rule]
            antecedent = ' & '.join(cond_strings[:-1])
            consequent = ' --> %s' % cond_strings[-1]
            self.rules_s_[leaf_id] = antecedent + consequent

        return self.rules_s_

    # ------------------------------------------------------------------
    # print_tree  helpers
    # ------------------------------------------------------------------
    def _split_feature_str(self, feat_list, coef_list, precision):
        """Restituisce la rappresentazione testuale della feature per print_tree."""
        if len(feat_list) == 1:
            return "%s" % self.feature_names[feat_list[0]]
        parts = [
            "%s %s" % (np.round(coef_list[i], precision), self.feature_names[feat_list[i]])
            for i in range(len(feat_list))
        ]
        return " + ".join(parts)

    def _split_cond_str(self, feat_list, coef_list, thr, cat, precision, cat_precision):
        """Restituisce la rappresentazione testuale della condizione di split per print_tree."""
        feat_s = self._split_feature_str(feat_list, coef_list, precision)
        if not cat:
            return "%s <= %s" % (feat_s, np.round(thr, precision))
        cond_s = "%s = %s" % (feat_s, np.round(thr, cat_precision))
        if cat_precision == 0:
            cond_s = cond_s.replace(".0", "")
        return cond_s

    # ------------------------------------------------------------------
    # print_tree
    # ------------------------------------------------------------------
    def print_tree(self, precision=2, cat_precision=0):
        nbr_features = self.__X.shape[1]
        rules = self.rules_to_tree_print_
        if self.feature_names is None:
            self.feature_names = ["__X%s" % i for i in range(nbr_features)]

        s_rules = ""
        for rule in rules:
            is_rule = rule[0]
            depth = rule[-1]
            ident = "  " * depth
            if is_rule:
                _, feat_list, coef_list, thr, cat, _ = rule
                cond_s = self._split_cond_str(feat_list, coef_list, thr, cat, precision, cat_precision)
                s = "%s|-+ if %s:" % (ident, cond_s)
            else:
                _, label, samples, support, node_id, _ = rule
                support = np.round(support, precision)
                s = "%s|--> label: %s (%s, %s)" % (ident, label, samples, support)
            s_rules += "%s\n" % s

        return s_rules
