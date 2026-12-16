import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))

# Sanitize the 'size' argument: UpSampling2D requires a tuple of 2 positive integers.
if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer, np.floating)):
        size = (int(size), int(size))
    else:
        size = tuple(int(v) for v in size)
    size = tuple(max(1, abs(v)) for v in size)
    data['size'] = size

# Sanitize the 'data_format' argument if present.
if 'data_format' in data and data['data_format'] not in (None, 'channels_first', 'channels_last'):
    data['data_format'] = None

tensorflow.keras.layers.UpSampling2D(**data)