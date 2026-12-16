import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))

if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None:
        data['negative_slope'] = 0.3
    else:
        ns = float(ns)
        data['negative_slope'] = abs(ns) if ns < 0 else ns

tensorflow.keras.layers.LeakyReLU(**data)