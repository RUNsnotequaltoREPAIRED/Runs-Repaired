import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
if 'pool_size' in data and data['pool_size'] is not None:
    ps = data['pool_size']
    if isinstance(ps, (int, float)):
        if ps <= 0:
            data['pool_size'] = 1
    elif isinstance(ps, (list, tuple)):
        data['pool_size'] = tuple(1 if (not isinstance(v, (int, float)) or v <= 0) else int(v) for v in ps)
tensorflow.keras.layers.MaxPool1D(**data)