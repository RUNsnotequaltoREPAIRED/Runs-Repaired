import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))

if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None:
        data['negative_slope'] = 0.3
    else:
        try:
            ns = float(ns)
        except (TypeError, ValueError):
            ns = 0.3
        if ns != ns:  # NaN check
            ns = 0.3
        if ns < 0:
            ns = abs(ns)
        data['negative_slope'] = ns

tensorflow.keras.layers.LeakyReLU(**data)