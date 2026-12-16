import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0961b4b67c4f6069b13af031dbb73dcc33bd8dff.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
        if not (0.0 <= rate <= 1.0):
            data['rate'] = 0.5
    except (TypeError, ValueError):
        data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)