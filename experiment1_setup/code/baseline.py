import numpy as np


class TrainMeanPredictor:
    def fit(self, Y, M):
        self.means = np.zeros(Y.shape[1], dtype=np.float32)
        self.available = M.sum(axis=0) > 0
        for j in range(Y.shape[1]):
            idx = M[:, j].astype(bool)
            self.means[j] = np.nanmean(Y[idx, j]) if idx.any() else np.nan
        global_mean = np.nanmean(Y[M.astype(bool)]) if M.any() else 0.0
        self.means = np.where(np.isfinite(self.means), self.means, global_mean).astype(np.float32)
        return self

    def predict(self, X_rows, task_idx):
        return np.full(len(X_rows), self.means[int(task_idx)], dtype=np.float32)


class PerTaskRidge:
    def __init__(self, alpha=1.0, min_train_rows=50):
        self.alpha = alpha
        self.min_train_rows = min_train_rows
        self.mean = TrainMeanPredictor()
        self.models = {}
        self.fallback_tasks = set()

    def fit(self, X, Y, M):
        self.mean.fit(Y, M)
        X = X.astype(np.float32)
        for j in range(Y.shape[1]):
            idx = M[:, j].astype(bool)
            if idx.sum() < self.min_train_rows:
                self.fallback_tasks.add(j)
                continue
            Xj = X[idx]
            yj = Y[idx, j].astype(np.float32)
            Xaug = np.hstack([Xj, np.ones((len(Xj), 1), dtype=np.float32)])
            try:
                A = Xaug.T @ Xaug + self.alpha * np.eye(Xaug.shape[1], dtype=np.float32)
                A[-1, -1] -= self.alpha
                w = np.linalg.solve(A, Xaug.T @ yj)
                self.models[j] = w.astype(np.float32)
            except np.linalg.LinAlgError:
                self.fallback_tasks.add(j)
        return self

    def predict(self, X_rows, task_idx):
        j = int(task_idx)
        if j not in self.models:
            return self.mean.predict(X_rows, j)
        Xaug = np.hstack([X_rows.astype(np.float32), np.ones((len(X_rows), 1), dtype=np.float32)])
        return Xaug @ self.models[j]
