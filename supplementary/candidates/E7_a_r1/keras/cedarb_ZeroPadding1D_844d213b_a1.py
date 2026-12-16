import pickle
import numpy as np
import tensorflow


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))


def _sanitize_padding(value):
    if isinstance(value, (list, tuple)):
        value = list(value)
        if len(value) == 1:
            value = [value[0], value[0]]
        return tuple(int(v) if v >= 0 else 0 for v in value)
    value = int(value)
    return value if value >= 0 else 0


if 'padding' in data and data['padding'] is not None:
    data['padding'] = _sanitize_padding(data['padding'])

tensorflow.keras.layers.ZeroPadding1D(**data)