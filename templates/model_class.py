"""<Model name> (<author, year>): <one-line description>.

Template for a custom model. Copy to ``src/svmscale/models/<name>.py``, rename the class and fill
in the TODOs. Contract (checked by the runner before any job): docs/integration_guide.md,
scenario C.

- Feature-map step: keep ``TransformerMixin`` and ``transform``; delete ``predict``.
- Final classifier step: switch to ``ClassifierMixin``, keep ``predict``; delete ``transform``.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyFeatureMap(BaseEstimator, TransformerMixin):
    # (1) Declare every parameter in __init__ with a default and ONLY store it under the same name.
    # (2) Randomness needs a parameter named exactly `random_state`; the runner sets it per seed.
    def __init__(self, gamma=1.0, n_components=1000, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    # (3) fit(X, y) returns self. Learned attributes end with `_`.
    def fit(self, X, y=None):
        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        # TODO: learn parameters from X, e.g. self.W_ = rng.normal(...).astype(np.float32)
        _ = rng
        return self

    # (4) Return float32 to save memory (an n x n_components matrix).
    def transform(self, X):
        # TODO: transform X with the learned attributes
        raise NotImplementedError

    # def predict(self, X):  # only for a final step (ClassifierMixin)
    #     ...
