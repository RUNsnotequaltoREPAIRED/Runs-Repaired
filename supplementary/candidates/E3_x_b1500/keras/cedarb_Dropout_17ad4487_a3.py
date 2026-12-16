import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))


def _to_scalar(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    return arr.ravel()[0].item()


if 'rate' in data and data['rate'] is not None:
    rate = float(_to_scalar(data['rate']))
    if rate < 0.0:
        rate = 0.0
    elif rate > 1.0:
        rate = 1.0
    data['rate'] = rate

if 'seed' in data and data['seed'] is not None:
    try:
        data['seed'] = int(_to_scalar(data['seed']))
    except Exception:
        data['seed'] = None

tensorflow.keras.layers.Dropout(**data)