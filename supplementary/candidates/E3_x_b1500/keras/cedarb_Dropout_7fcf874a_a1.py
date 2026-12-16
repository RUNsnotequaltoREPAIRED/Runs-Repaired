import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))


def _coerce_rate(value, default=0.5):
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return default
        value = value[0]
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(rate) or np.isinf(rate):
        return default
    if rate < 0.0:
        return 0.0
    if rate > 1.0:
        return 1.0
    return rate


data['rate'] = _coerce_rate(data.get('rate', 0.5))

tensorflow.keras.layers.Dropout(**data)