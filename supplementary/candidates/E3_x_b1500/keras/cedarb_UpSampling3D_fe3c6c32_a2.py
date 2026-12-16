import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list, np.ndarray)):
        data['size'] = tuple(max(1, int(abs(int(v)))) for v in size)
    else:
        data['size'] = max(1, int(abs(int(size))))

tensorflow.keras.layers.UpSampling3D(**data)