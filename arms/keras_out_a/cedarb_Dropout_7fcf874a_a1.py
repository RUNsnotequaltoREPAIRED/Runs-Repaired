import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))


def _sanitize_rate(value):
    try:
        f = float(value)
        if 0.0 <= f <= 1.0:
            return f
    except (TypeError, ValueError):
        pass
    return 0.5


if 'rate' in data:
    data['rate'] = _sanitize_rate(data['rate'])

tensorflow.keras.layers.Dropout(**data)