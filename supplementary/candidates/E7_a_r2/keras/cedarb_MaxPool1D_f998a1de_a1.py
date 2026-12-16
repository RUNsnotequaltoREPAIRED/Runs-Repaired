import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))


def _make_positive(value):
    if isinstance(value, (int, np.integer, float)):
        value = int(abs(value))
        return value if value > 0 else 1
    return value


def _sanitize_struct(value):
    if isinstance(value, (list, tuple)):
        return type(value)(_sanitize_struct(item) for item in value)
    return _make_positive(value)


if 'pool_size' in data and data['pool_size'] is not None:
    data['pool_size'] = _sanitize_struct(data['pool_size'])

if 'strides' in data and data['strides'] is not None:
    data['strides'] = _sanitize_struct(data['strides'])

if 'padding' in data and data['padding'] not in ('valid', 'same'):
    data['padding'] = 'valid'

if 'data_format' in data and data['data_format'] not in ('channels_first', 'channels_last'):
    data['data_format'] = 'channels_last'

tensorflow.keras.layers.MaxPool1D(**data)