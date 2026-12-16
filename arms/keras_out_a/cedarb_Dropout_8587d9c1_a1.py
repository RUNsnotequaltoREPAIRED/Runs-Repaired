import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p'
data = pickle.load(open(path, 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        value = value.ravel()
        if value.size == 0:
            return 0.0
        value = value[0]
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            return 0.0
        value = value[0]
    return value


data = {key: to_scalar(value) for key, value in data.items()}

if 'rate' in data:
    data['rate'] = float(np.clip(float(data['rate']), 0.0, 1.0))

tensorflow.keras.layers.Dropout(**data)