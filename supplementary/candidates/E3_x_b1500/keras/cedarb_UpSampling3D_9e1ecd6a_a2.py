import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9e1ecd6a56bcc4f17aa29d31f505275cca12ad98.p', 'rb'))

# Sanitize the `size` argument so it is a tuple of 3 positive Python integers.
if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size), int(size))
    else:
        size = tuple(int(s) for s in size)
    size = tuple(max(1, abs(s)) for s in size)
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)