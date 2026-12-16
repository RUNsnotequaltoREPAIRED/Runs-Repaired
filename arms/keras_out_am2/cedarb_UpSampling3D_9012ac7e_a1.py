import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9012ac7e9cf9f4316e92a354bc8662302febd081.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, int(abs(s))) if isinstance(s, (int, np.integer)) else 2 for s in size)
    else:
        data['size'] = (2, 2, 2)

tensorflow.keras.layers.UpSampling3D(**data)