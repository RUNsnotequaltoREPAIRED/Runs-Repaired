import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return value.ravel()[0].item()
    return value


data = {key: _to_scalar(val) for key, val in data.items()}

if 'rate' in data:
    rate = float(data['rate'])
    if not 0 <= rate <= 1:
        rate = float(np.clip(rate, 0.0, 1.0))
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)