"""
Loss functions for Siamese network training.
"""

from tensorflow.keras import backend as K


def euclidean_distance(vects):
    """
    Computes the Euclidean distance between two tensors.

    This function is used in a Lambda layer to compute the distance
    between two embeddings in the Siamese network.

    Args:
        vects: Tuple of (x, y), each of shape (batch_size, embedding_dim)

    Returns:
        Distance tensor of shape (batch_size, 1)
    """
    x, y = vects
    sum_square = K.sum(K.square(x - y), axis=1, keepdims=True)
    return K.sqrt(K.maximum(sum_square, K.epsilon()))


def eucl_dist_output_shape(shapes):
    """
    Output shape for euclidean_distance Lambda layer.

    Keras needs this when using the function in a Lambda layer.

    Args:
        shapes: Tuple of input shapes

    Returns:
        Output shape tuple
    """
    shape1, shape2 = shapes
    return (shape1[0], 1)


def make_contrastive_loss(margin: float = 1.0):
    """
    Contrastive loss (Hadsell et al., 2006) with a configurable margin.

        L = y * d^2 + (1 - y) * max(margin - d, 0)^2

    where y is 1 for same-person pairs and 0 otherwise, and d is the
    Euclidean distance between the two embeddings.

    Args:
        margin: Minimum distance enforced between different-person pairs

    Returns:
        A Keras-compatible loss function ``loss(y_true, y_pred)``
    """
    def contrastive_loss(y_true, y_pred):
        square_pred = K.square(y_pred)
        margin_square = K.square(K.maximum(margin - y_pred, 0))
        return K.mean(y_true * square_pred + (1 - y_true) * margin_square)

    contrastive_loss.__name__ = "contrastive_loss"
    return contrastive_loss


# Default loss with margin = 1.0
contrastive_loss = make_contrastive_loss(1.0)
