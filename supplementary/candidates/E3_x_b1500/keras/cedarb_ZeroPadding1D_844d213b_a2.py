import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))

if 'padding' in data and data['padding'] is not None:
    p = data['padding']
    if isinstance(p, (int, np.integer, float)):
        p = int(p)
        if p < 0:
            p = abs(p)
        data['padding'] = (p, p)
    elif isinstance(p, (tuple, list)):
        vals = []
        for v in p:
            v = int(v)
            if v < 0:
                v = abs(v)
            vals.append(v)
        if len(vals) == 1:
            vals = [vals[0], vals[0]]
        data['padding'] = tuple(vals)

tensorflow.keras.layers.ZeroPadding1D(**data)