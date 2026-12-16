import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/9e8e4f1dcb301e768b879680882df3ded85eb0e7.p', 'rb'))

if 'strides' in data and data['strides'] is not None:
    strides = data['strides']
    if hasattr(strides, '__len__'):
        data['strides'] = tuple(max(1, int(abs(s))) for s in strides)
    else:
        data['strides'] = max(1, int(abs(strides)))

if 'pool_size' in data and data['pool_size'] is not None:
    pool_size = data['pool_size']
    if hasattr(pool_size, '__len__'):
        data['pool_size'] = tuple(max(1, int(abs(p))) for p in pool_size)
    else:
        data['pool_size'] = max(1, int(abs(pool_size)))

tensorflow.keras.layers.AveragePooling3D(**data)