import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Custom feature hashing transformer
class CategoryTokenHasher(BaseEstimator, TransformerMixin):

    def __init__(self, n_features=2**18):
        self.n_features = n_features

    def fit(self, X, y=None):

        self.feature_names_ = list(X.columns)

        self.hasher_ = FeatureHasher(
            n_features=self.n_features,
            input_type="string",
            alternate_sign=False
        )

        return self

    def transform(self, X):

        def generate_tokens():

            for row in X.itertuples(index=False, name=None):

                tokens = []

                for col, value in zip(self.feature_names_, row):

                    if pd.isna(value):
                        value = "__MISSING__"

                    tokens.append(f"{col}={value}")

                yield tokens

        return self.hasher_.transform(generate_tokens())


# Identify feature groups
def identify_features(df, threshold=1000):

    numerical_cols = [
        col for col in df.columns
        if col.startswith("intCol_")
    ]

    categorical_cols = [
        col for col in df.columns
        if col.startswith("catCol_")
    ]

    cardinality = df[categorical_cols].nunique()

    low_cardinality_cols = cardinality[
        cardinality <= threshold
    ].index.tolist()

    high_cardinality_cols = cardinality[
        cardinality > threshold
    ].index.tolist()

    return (
        numerical_cols,
        low_cardinality_cols,
        high_cardinality_cols
    )


# Build preprocessing pipeline
def build_preprocessor(df):

    (
        numerical_cols,
        low_cardinality_cols,
        high_cardinality_cols
    ) = identify_features(df)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("scaler", StandardScaler(
            with_mean=False
        ))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="__MISSING__"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=20
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical_cols
            ),
            (
                "low_cat",
                categorical_pipeline,
                low_cardinality_cols
            ),
            (
                "high_cat",
                CategoryTokenHasher(),
                high_cardinality_cols
            )
        ],
        remainder="drop",
        sparse_threshold=1.0
    )

    return preprocessor