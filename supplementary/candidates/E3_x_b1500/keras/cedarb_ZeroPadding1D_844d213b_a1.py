import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))

if 'padding' in data and data['padding'] is not None:
    p = data['padding']
    if isinstance(p, (list, tuple)):
        data['padding'] = tuple(int(v) if int(v) >= 0 else 0 for v in p)
    elif isinstance(p, (int, float, np.integer, np.floating)):
        p = int(p)
        data['padding'] = p if p >= 0 else 0

tensorflow.keras.layers.ZeroPadding1D(**data)