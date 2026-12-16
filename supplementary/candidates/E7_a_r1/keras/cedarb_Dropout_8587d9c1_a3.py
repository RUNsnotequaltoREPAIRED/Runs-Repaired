import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))


def to_scalar(v):
    if isinstance(v, np.ndarray):
        flat = v.ravel()
        v = flat[0] if flat.size > 0 else 0
    elif isinstance(v, (list, tuple)):
        v = v[0] if len(v) > 0 else 0
    return v


for k in list(data.keys()):
    data[k] = to_scalar(data[k])

if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)