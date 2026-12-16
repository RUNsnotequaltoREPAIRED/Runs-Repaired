import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list, np.ndarray)):
        data['size'] = tuple(max(1, int(abs(int(v)))) for v in size)
    else:
        data['size'] = max(1, int(abs(int(size))))

tensorflow.keras.layers.UpSampling2D(**data)