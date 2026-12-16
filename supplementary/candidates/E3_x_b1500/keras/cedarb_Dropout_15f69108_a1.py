import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))


def to_scalar(value, default):
    if isinstance(value, (np.ndarray, list, tuple)):
        arr = np.asarray(value).ravel()
        if arr.size == 0:
            return default
        return arr.flat[0].item()
    return value


if 'rate' in data:
    rate = to_scalar(data['rate'], 0.0)
    rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

if 'seed' in data and data['seed'] is not None:
    data['seed'] = int(to_scalar(data['seed'], 0))

if 'noise_shape' in data and data['noise_shape'] is not None:
    ns = np.asarray(data['noise_shape']).ravel()
    data['noise_shape'] = tuple(int(v) for v in ns)

tensorflow.keras.layers.Dropout(**data)