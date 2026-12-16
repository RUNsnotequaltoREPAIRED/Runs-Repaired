import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))


def _sanitize_cropping(value):
    if isinstance(value, (int, np.integer)):
        value = (int(value), int(value))
    elif isinstance(value, (list, tuple)):
        value = tuple(int(v) for v in value)
        if len(value) == 1:
            value = (value[0], value[0])
    else:
        value = (0, 0)
    return tuple(max(0, v) for v in value)


if 'cropping' in data:
    data['cropping'] = _sanitize_cropping(data['cropping'])

tensorflow.keras.layers.Cropping1D(**data)