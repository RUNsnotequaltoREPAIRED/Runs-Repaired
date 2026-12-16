import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))


def _sanitize_padding(value):
    if isinstance(value, (tuple, list)):
        cleaned = []
        for v in value:
            if isinstance(v, (int, np.integer)) and v >= 0:
                cleaned.append(int(v))
            else:
                cleaned.append(1)
        if len(cleaned) == 2:
            return tuple(cleaned)
        return (1, 1)
    if isinstance(value, (int, np.integer)) and value >= 0:
        return int(value)
    return 1


if 'padding' in data:
    data['padding'] = _sanitize_padding(data['padding'])

tensorflow.keras.layers.ZeroPadding1D(**data)