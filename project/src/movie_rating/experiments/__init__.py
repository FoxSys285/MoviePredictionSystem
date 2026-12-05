"""Independent workspace for baseline and improved movie-rating experiments."""

ALGORITHM_IDS = ("linear", "xgboost", "svd", "ncf")
SPLIT_STRATEGY = "per_user_temporal"
DEFAULT_SVD_METHOD = "svd_aupd"
SVD_GENRE_METHOD = "svd_plus_plus_genre"
SVD_GENRE_TAG_METHOD = "svd_genre_tags"
SVD_IMPROVEMENT_METHODS = (
    (DEFAULT_SVD_METHOD, "SVD-AUPD"),
    (SVD_GENRE_TAG_METHOD, "SVD + Genre Embeddings + Compressed Tag Features"),
)
SVD_METHOD_NAMES = dict(SVD_IMPROVEMENT_METHODS)
SVD_RESULT_METHOD_NAMES = {**SVD_METHOD_NAMES, SVD_GENRE_METHOD: "SVD++ with Genre Embeddings"}


def resolve_improvement_method(variant, method):
    """Use one SVD method per improved run and none for baseline runs."""
    if variant == "baseline":
        if method is not None:
            raise ValueError("Phương án cải tiến chỉ dùng cho lượt SVD cải tiến.")
        return None
    if method is None:
        return DEFAULT_SVD_METHOD
    if not isinstance(method, str) or method not in SVD_METHOD_NAMES:
        raise ValueError("Chọn SVD-AUPD hoặc SVD + Genre Embeddings + Compressed Tag Features.")
    return method
