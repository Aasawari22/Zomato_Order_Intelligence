
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import build_features


class RestaurantFrequencyFeatureBuilder(
    BaseEstimator,
    TransformerMixin
):
    """
    Learn restaurant frequency from training data and use it
    when building features for training or new orders.
    """

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"]
            .astype(str)
            .value_counts()
            .to_dict()
        )

        return self

    def transform(self, X):
        if not hasattr(self, "freq_counts_"):
            raise RuntimeError(
                "Feature builder must be fitted before transform."
            )

        return build_features(
            X,
            freq_counts=self.freq_counts_
        )
