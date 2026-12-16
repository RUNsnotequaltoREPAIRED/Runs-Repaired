import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))

if 'pool_size' in data and data['pool_size'] is not None:
    ps = data['pool_size']
    if isinstance(ps, (list, tuple)):
        data['pool_size'] = tuple(
            (abs(int(v)) if int(v) < 0 else int(v)) if int(v) != 0 else 1
            for v in ps
        )
    else:
        v = int(ps)
        data['pool_size'] = abs(v) if v < 0 else (1 if v == 0 else v)

tensorflow.keras.layers.MaxPool1D(**data)