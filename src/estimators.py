"""Normal-reference anomaly estimator: higher empirical anomaly percentile = more unusual."""
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.ensemble import IsolationForest
class NormalIsolationForest(ClassifierMixin,BaseEstimator):
    def __init__(self,seed=42,n_estimators=150):
        self.seed=seed;self.n_estimators=n_estimators
    def fit(self,X,y):
        self.feature_names_in_=np.asarray(X.columns,object)
        self.model_=IsolationForest(n_estimators=self.n_estimators,max_samples=512,random_state=self.seed,n_jobs=1)
        normal=X[np.asarray(y)==0]
        self.model_.fit(normal)
        self.ref_=np.sort(-self.model_.score_samples(normal));self.classes_=np.array([0,1])
        return self
    def predict_proba(self,X):
        # Monotonic empirical anomaly percentile, NOT a calibrated probability.
        raw=-self.model_.score_samples(X)
        p=np.searchsorted(self.ref_,raw,side='right')/len(self.ref_)
        return np.c_[1-p,p]
