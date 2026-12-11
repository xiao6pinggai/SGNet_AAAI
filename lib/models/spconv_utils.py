import spconv.pytorch as spconv


def replace_feature(sparse_tensor, features):
    return sparse_tensor.replace_feature(features)
