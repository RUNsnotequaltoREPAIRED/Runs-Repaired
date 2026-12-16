import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))

if data.get('size') is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)) or np.isscalar(size):
        data['size'] = max(int(abs(size)), 1)
    else:
        data['size'] = tuple(max(int(abs(s)), 1) for s in size)

tensorflow.keras.layers.UpSampling3D(**data)