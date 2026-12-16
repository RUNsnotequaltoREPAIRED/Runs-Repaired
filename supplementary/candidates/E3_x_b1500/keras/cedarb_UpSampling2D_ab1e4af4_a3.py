import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))

if data.get('size') is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    else:
        size = tuple(int(v) for v in size)
    size = tuple(max(1, abs(v)) for v in size)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)