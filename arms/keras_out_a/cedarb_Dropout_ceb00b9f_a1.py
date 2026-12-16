import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p'
data = pickle.load(open(path, 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return 0.0
        value = value.reshape(-1)[0].item()
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    return value


data = {k: to_scalar(v) for k, v in data.items()}

if 'rate' in data and isinstance(data['rate'], (int, float)):
    data['rate'] = float(min(max(data['rate'], 0.0), 1.0))

tensorflow.keras.layers.Dropout(**data)