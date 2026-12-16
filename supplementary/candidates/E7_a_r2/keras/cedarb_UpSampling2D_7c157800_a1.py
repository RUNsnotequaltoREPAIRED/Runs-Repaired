import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))

if 'size' in data and data['size'] is not None:
    raw_size = data['size']
    if isinstance(raw_size, (int, np.integer)):
        raw_size = (int(raw_size), int(raw_size))
    else:
        raw_size = tuple(int(v) for v in raw_size)
    if len(raw_size) == 1:
        raw_size = (raw_size[0], raw_size[0])
    sanitized_size = tuple(int(v) if v > 0 else 2 for v in raw_size)
    data['size'] = sanitized_size

tensorflow.keras.layers.UpSampling2D(**data)