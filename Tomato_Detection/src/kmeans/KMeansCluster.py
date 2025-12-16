import numpy as np
import pickle
import os
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils.data_loader import load_data

class KMeansCluster:
    def __init__(self, k=2, bins=32, use_normalization=True, normalization_type='standard'):

        self.bins = bins
        self.k = k
        self.kmeans = KMeans(
            n_clusters=k, 
            n_init=50,           
            max_iter=300,        
            random_state=42,
            algorithm='elkan'    
        )
        self.cluster_to_label = {}
        self.use_normalization = use_normalization
        self.normalization_type = normalization_type
        self.scaler = None
        self.inertia_history = []  

    def _normalize_features(self, X, fit=False):
        if not self.use_normalization:
            return X
            
        if fit:
            if self.normalization_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            return self.scaler.fit_transform(X)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Train the model first.")
            return self.scaler.transform(X)

    def train(self, split="train"):
        X, y = load_data(split, bins=self.bins)
        
        X_normalized = self._normalize_features(X, fit=True)
        
        self.inertia_history = []
        for n_iter in range(1, 51): 
            temp_kmeans = KMeans(
                n_clusters=self.k,
                n_init=1,
                max_iter=n_iter,
                random_state=42,
                algorithm='elkan'
            )
            temp_kmeans.fit(X_normalized)
            self.inertia_history.append(temp_kmeans.inertia_)
        
        self.kmeans.fit(X_normalized)
        clusters = self.kmeans.labels_

        for cluster_id in range(self.k):
            labels_in_cluster = y[clusters == cluster_id]
            if len(labels_in_cluster) == 0:
                self.cluster_to_label[cluster_id] = 0
            else:
                counts = np.bincount(labels_in_cluster, minlength=2)
                self.cluster_to_label[cluster_id] = int(np.argmax(counts))
        
        print(f"\nKMeans Training Complete:")
        print(f"  - Number of clusters: {self.k}")
        print(f"  - Inertia (within-cluster sum of squares): {self.kmeans.inertia_:.2f}")
        print(f"  - Number of iterations: {self.kmeans.n_iter_}")

    def predict(self, X):
        X_normalized = self._normalize_features(X, fit=False)
        clusters = self.kmeans.predict(X_normalized)
        return np.array([self.cluster_to_label[c] for c in clusters])
    
    def get_cluster_composition(self, X, y):
        X_normalized = self._normalize_features(X, fit=False)
        clusters = self.kmeans.predict(X_normalized)
        composition = {}

        for c in range(self.k):
            mask = clusters == c
            fresh = np.sum((mask) & (y == 0))
            rotten = np.sum((mask) & (y == 1))
            total = fresh + rotten
            
            purity = max(fresh, rotten) / total if total > 0 else 0

            composition[c] = {
                "fresh": int(fresh),
                "rotten": int(rotten),
                "total": int(total),
                "purity": purity,
                "assigned_label": self.cluster_to_label.get(c, -1)
            }

        return composition

    def evaluate(self, split):
        X, y = load_data(split, bins=self.bins)
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        print(f"Accuracy on {split} set: {accuracy * 100:.2f}%")
        return accuracy
    
    def compute_metrics(self, X, y):
        y_pred = self.predict(X)
        y_true = y
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        accuracy = (tp + tn) / len(y_true)

        precision_rotten = tp / (tp + fp + 1e-9)
        recall_rotten = tp / (tp + fn + 1e-9)
        f1_rotten = 2 * precision_rotten * recall_rotten / (precision_rotten + recall_rotten + 1e-9)

        precision_fresh = tn / (tn + fn + 1e-9)
        recall_fresh = tn / (tn + fp + 1e-9)
        f1_fresh = 2 * precision_fresh * recall_fresh / (precision_fresh + recall_fresh + 1e-9)

        macro_f1 = (f1_fresh + f1_rotten) / 2

        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "loss": 0.0,  
            "fresh": {
                "precision": precision_fresh,
                "recall": recall_fresh,
                "f1": f1_fresh
            },
            "rotten": {
                "precision": precision_rotten,
                "recall": recall_rotten,
                "f1": f1_rotten
            },
            "confusion_matrix": {
                "true_fresh": int(tn),
                "true_rotten": int(tp),
                "false_fresh": int(fn),
                "false_rotten": int(fp)
            }
        }

    def get_inertia_history(self):
        return self.inertia_history
    
    def compute_roc_curve(self, X, y):
        X_normalized = self._normalize_features(X, fit=False)
        
        rotten_clusters = [c for c, label in self.cluster_to_label.items() if label == 1]
        
        if len(rotten_clusters) == 0:
            print("Warning: No clusters mapped to rotten class. Using cluster 0.")
            rotten_clusters = [0]
        
        distances = self.kmeans.transform(X_normalized)
        
        if len(rotten_clusters) == 1:
            scores = -distances[:, rotten_clusters[0]]
        else:
            rotten_distances = distances[:, rotten_clusters]
            scores = -np.min(rotten_distances, axis=1)
        
        sorted_indices = np.argsort(scores)[::-1] 
        y_sorted = y[sorted_indices]
        
        total_positive = np.sum(y == 1)
        total_negative = np.sum(y == 0)
        
        if total_positive == 0 or total_negative == 0:
            print("Warning: Only one class present in the data.")
            return {'fpr': [0, 1], 'tpr': [0, 1], 'auc': 0.5}
        
        tpr_list = [0]
        fpr_list = [0]
        
        true_positives = 0
        false_positives = 0
        
        for i in range(len(y_sorted)):
            if y_sorted[i] == 1:
                true_positives += 1
            else:
                false_positives += 1
            
            tpr = true_positives / total_positive
            fpr = false_positives / total_negative
            
            tpr_list.append(tpr)
            fpr_list.append(fpr)
        
        auc = 0
        for i in range(1, len(fpr_list)):
            auc += (fpr_list[i] - fpr_list[i-1]) * (tpr_list[i] + tpr_list[i-1]) / 2
        
        return {
            'fpr': fpr_list,
            'tpr': tpr_list,
            'auc': auc
        }

    def save_model(self, path):
        model_data = {
            'kmeans': self.kmeans,
            'cluster_to_label': self.cluster_to_label,
            'k': self.k,
            'bins': self.bins,
            'scaler': self.scaler,
            'use_normalization': self.use_normalization,
            'normalization_type': self.normalization_type,
            'inertia_history': self.inertia_history
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, path):
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        self.kmeans = model_data['kmeans']
        self.cluster_to_label = model_data['cluster_to_label']
        self.k = model_data['k']
        self.bins = model_data['bins']
        self.scaler = model_data.get('scaler', None)
        self.use_normalization = model_data.get('use_normalization', False)
        self.normalization_type = model_data.get('normalization_type', 'standard')
        self.inertia_history = model_data.get('inertia_history', [])
