import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))
if 'padding' in data and data['padding'] is not None:
    p = data['padding']
    if isinstance(p, (list, tuple)):
        data['padding'] = tuple(int(abs(v)) for v in p)
    else:
        data['padding'] = int(abs(p))
else:
    data['padding'] = 1
tensorflow.keras.layers.ZeroPadding1D(**data)