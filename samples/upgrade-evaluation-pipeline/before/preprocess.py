from sklearn.preprocessing import OneHotEncoder


def encoders():
    dense_kept = OneHotEncoder(sparse=False)
    dense_lost = OneHotEncoder(sparse=False)
    already_compatible = OneHotEncoder(sparse_output=True)
    still_legacy = OneHotEncoder(sparse=True)
    return dense_kept, dense_lost, already_compatible, still_legacy
