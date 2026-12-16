import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))

# Sanitize the `size` argument so it is a tuple of 2 positive integers,
# as required by UpSampling2D.
if 'size' in data and data['size'] is not None:
    raw_size = data['size']
    if isinstance(raw_size, (int, np.integer)):
        raw_size = (int(raw_size),)
    elif isinstance(raw_size, (list, tuple, np.ndarray)):
        raw_size = tuple(int(v) for v in raw_size)
    else:
        raw_size = (2,)
    if len(raw_size) == 1:
        raw_size = (raw_size[0], raw_size[0])
    if len(raw_size) != 2:
        raw_size = (2, 2)
    data['size'] = tuple(max(1, abs(int(v))) for v in raw_size)

tensorflow.keras.layers.UpSampling2D(**data)