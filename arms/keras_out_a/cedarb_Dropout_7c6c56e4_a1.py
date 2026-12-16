import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[0]
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        value = value[0]
    if isinstance(value, np.generic):
        value = value.item()
    return value


data = {key: to_scalar(val) for key, val in data.items()}

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    try:
        if not 0 <= rate <= 1:
            rate = 0.5
    except TypeError:
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)