import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))
if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None:
        data['negative_slope'] = 0.3
    else:
        try:
            ns = float(ns)
        except (TypeError, ValueError):
            ns = 0.3
        if ns < 0:
            ns = 0.3
        data['negative_slope'] = ns
tensorflow.keras.layers.LeakyReLU(**data)