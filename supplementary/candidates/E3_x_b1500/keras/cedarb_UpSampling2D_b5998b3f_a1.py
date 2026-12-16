import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))

# Sanitize the `size` argument so it is a tuple of 2 positive integers.
if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    else:
        size = tuple(int(v) for v in size)
    size = (max(1, abs(size[0])), max(1, abs(size[1])))
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)