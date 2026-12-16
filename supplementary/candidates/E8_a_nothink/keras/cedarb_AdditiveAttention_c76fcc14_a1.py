import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/c76fcc14cd7abd358f59ce5f3d81b7c4d3400cfd.p', 'rb'))

if isinstance(data, dict):
    valid_keys = {'use_scale', 'dropout'}
    filtered = {}
    for k, v in data.items():
        if k in valid_keys and not isinstance(v, complex):
            filtered[k] = v
    tensorflow.keras.layers.AdditiveAttention(**filtered)
else:
    tensorflow.keras.layers.AdditiveAttention()