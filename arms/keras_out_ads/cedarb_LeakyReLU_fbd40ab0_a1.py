import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))

if isinstance(data, dict) and 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None or ns < 0:
        data['negative_slope'] = abs(ns) if ns is not None else 0.0

tensorflow.keras.layers.LeakyReLU(**data)