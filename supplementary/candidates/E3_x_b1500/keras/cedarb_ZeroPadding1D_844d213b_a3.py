import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))

if 'padding' in data:
    padding = data['padding']
    if isinstance(padding, int):
        if padding < 0:
            padding = abs(padding)
        data['padding'] = (padding, padding)
    elif isinstance(padding, (list, tuple)):
        padding = list(padding)
        for i in range(len(padding)):
            if not isinstance(padding[i], int) or padding[i] < 0:
                padding[i] = 0
        data['padding'] = tuple(padding)

tensorflow.keras.layers.ZeroPadding1D(**data)