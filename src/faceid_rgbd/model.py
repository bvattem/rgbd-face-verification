"""
Model architecture for FaceID RGBD Siamese network.

This module implements a SqueezeNet-inspired architecture for face recognition
using RGBD images. The architecture is exactly as defined in the original notebook.
"""

import logging
from typing import Tuple
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Activation, BatchNormalization,
    Dropout, Flatten, Dense, Lambda, concatenate
)
from tensorflow.keras import backend as K

from .losses import euclidean_distance


def fire(x, squeeze: int = 16, expand: int = 64):
    """
    Fire module from SqueezeNet architecture.

    A fire module consists of:
    1. Squeeze layer: 1x1 convolution to reduce channels
    2. Expand layer: parallel 1x1 and 3x3 convolutions concatenated

    Args:
        x: Input tensor
        squeeze: Number of filters in squeeze layer
        expand: Number of filters in each expand branch (1x1 and 3x3)

    Returns:
        Output tensor with (expand * 2) channels
    """
    # 1x1 squeeze
    x = Conv2D(squeeze, (1, 1), padding='valid')(x)
    x = Activation('relu')(x)

    # 1x1 expand
    left = Conv2D(expand, (1, 1), padding='valid')(x)
    left = Activation('relu')(left)

    # 3x3 expand
    right = Conv2D(expand, (3, 3), padding='same')(x)
    right = Activation('relu')(right)

    # Concatenate expand filters
    x = concatenate([left, right], axis=3)
    return x


def build_squeezenet_base(input_shape: Tuple[int, int, int] = (200, 200, 4)):
    """
    Build the SqueezeNet-inspired base model.

    This is the feature extraction backbone that processes RGBD images.
    Architecture matches the original notebook exactly.

    Args:
        input_shape: Input image shape (height, width, channels)

    Returns:
        Keras Model that outputs feature maps
    """
    img_input = Input(shape=input_shape)

    # Initial conv block
    x = Conv2D(64, (5, 5), strides=(2, 2), padding='valid')(img_input)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)

    # Fire modules group 1
    x = fire(x, squeeze=16, expand=16)
    x = fire(x, squeeze=16, expand=16)
    x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)

    # Fire modules group 2
    x = fire(x, squeeze=32, expand=32)
    x = fire(x, squeeze=32, expand=32)
    x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)

    # Fire modules group 3
    x = fire(x, squeeze=48, expand=48)
    x = fire(x, squeeze=48, expand=48)

    # Fire modules group 4
    x = fire(x, squeeze=64, expand=64)
    x = fire(x, squeeze=64, expand=64)

    # Dropout and final conv
    x = Dropout(0.2)(x)
    x = Conv2D(512, (1, 1), padding='same')(x)
    out = Activation('relu')(x)

    model = Model(img_input, out, name='squeezenet_base')
    return model


def build_embedding_model(
    input_shape: Tuple[int, int, int] = (200, 200, 4),
    embedding_dim: int = 128,
    dropout_rate: float = 0.2
):
    """
    Build the embedding model that outputs L2-normalized feature vectors.

    This model takes the SqueezeNet base and adds dense layers to produce
    a fixed-size embedding suitable for metric learning.

    Args:
        input_shape: Input image shape (height, width, channels)
        embedding_dim: Dimension of output embedding (default: 128)
        dropout_rate: Dropout rate (default: 0.2)

    Returns:
        Keras Model that outputs L2-normalized embeddings of shape (embedding_dim,)
    """
    # Build base model
    base_model = build_squeezenet_base(input_shape)

    # Add embedding head
    im_in = Input(shape=input_shape)
    x = base_model(im_in)

    # Flatten and dense layers
    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(dropout_rate)(x)

    # Final embedding layer
    feat_x = Dense(embedding_dim, activation="linear")(x)

    # L2 normalization (critical for contrastive learning)
    feat_x = Lambda(lambda x: K.l2_normalize(x, axis=1))(feat_x)

    model = Model(inputs=im_in, outputs=feat_x, name='embedding_model')
    return model


def build_siamese_model(
    input_shape: Tuple[int, int, int] = (200, 200, 4),
    embedding_dim: int = 128,
    dropout_rate: float = 0.2
):
    """
    Build the complete Siamese network for face verification.

    This model takes two RGBD images as input, passes them through
    shared embedding layers, and outputs the Euclidean distance
    between their embeddings.

    Args:
        input_shape: Input image shape (height, width, channels)
        embedding_dim: Dimension of embeddings (default: 128)
        dropout_rate: Dropout rate (default: 0.2)

    Returns:
        Tuple of (siamese_model, embedding_model) where:
            - siamese_model: Takes two images and outputs distance
            - embedding_model: Takes one image and outputs embedding
    """
    logging.info("Building Siamese network...")

    # Build embedding model (shared weights)
    embedding_model = build_embedding_model(
        input_shape=input_shape,
        embedding_dim=embedding_dim,
        dropout_rate=dropout_rate
    )

    logging.info(f"Embedding model built. Output dimension: {embedding_dim}")

    # Siamese inputs
    im_in1 = Input(shape=input_shape, name='input_1')
    im_in2 = Input(shape=input_shape, name='input_2')

    # Get embeddings using shared weights
    feat_x1 = embedding_model(im_in1)
    feat_x2 = embedding_model(im_in2)

    # Compute Euclidean distance
    lambda_merge = Lambda(euclidean_distance, name='distance')([feat_x1, feat_x2])

    # Build final model
    siamese_model = Model(
        inputs=[im_in1, im_in2],
        outputs=lambda_merge,
        name='siamese_model'
    )

    logging.info("Siamese model built successfully")

    return siamese_model, embedding_model
