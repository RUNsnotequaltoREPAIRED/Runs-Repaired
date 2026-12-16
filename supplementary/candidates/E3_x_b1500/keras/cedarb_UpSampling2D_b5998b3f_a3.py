import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))

# Sanitize the 'size' argument: convert numpy integers to plain ints
# and replace non-positive values with valid positive ones.
if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(abs(int(v)), 1) for v in size)
    else:
        data['size'] = max(abs(int(size)), 1)

tensorflow.keras.layers.UpSampling2D(**data)