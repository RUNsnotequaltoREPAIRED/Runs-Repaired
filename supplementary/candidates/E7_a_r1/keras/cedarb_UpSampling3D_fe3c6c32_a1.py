import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))

if isinstance(data, dict) and data.get('size') is not None:
    size = data['size']
    if isinstance(size, (list, tuple, np.ndarray)):
        size = [int(v) for v in np.atleast_1d(size)]
        data['size'] = tuple(max(abs(v), 1) for v in size)
    elif isinstance(size, (int, float, np.integer, np.floating)):
        data['size'] = max(abs(int(size)), 1)

tensorflow.keras.layers.UpSampling3D(**data)