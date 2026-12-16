import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
if 'pool_size' in data and data['pool_size'] is not None:
    ps = data['pool_size']
    if isinstance(ps, (tuple, list)):
        data['pool_size'] = tuple(max(1, int(abs(v))) for v in ps)
    else:
        data['pool_size'] = max(1, int(abs(ps)))
tensorflow.keras.layers.MaxPool1D(**data)