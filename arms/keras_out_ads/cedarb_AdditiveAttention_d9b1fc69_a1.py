import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/d9b1fc6998af6123a97f81988b05ef3dd27cf627.p', 'rb'))

valid_kwargs = {
    'use_scale', 'dropout',
    'name', 'trainable', 'dtype', 'dynamic', 'autocast',
    'activity_regularizer', 'input_dim', 'input_shape', 'batch_input_shape',
    'batch_size', 'weights', 'input_dtype',
}

if isinstance(data, dict):
    data = {k: v for k, v in data.items() if k in valid_kwargs}

tensorflow.keras.layers.AdditiveAttention(**data)