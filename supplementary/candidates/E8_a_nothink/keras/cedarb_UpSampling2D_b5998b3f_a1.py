import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))

def sanitize_size(size):
    if isinstance(size, (list, tuple)):
        size = tuple(max(1, int(s)) for s in size)
    elif size is not None:
        size = max(1, int(size))
    return size

if 'size' in data:
    data['size'] = sanitize_size(data['size'])

tensorflow.keras.layers.UpSampling2D(**data)