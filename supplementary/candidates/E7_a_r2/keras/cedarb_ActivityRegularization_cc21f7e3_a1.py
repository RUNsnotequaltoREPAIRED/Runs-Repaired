import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))


def _sanitize_reg_value(value):
    if value is None:
        return value
    try:
        return abs(float(value))
    except (TypeError, ValueError):
        return 0.0


for _key in ('l1', 'l2'):
    if _key in data:
        data[_key] = _sanitize_reg_value(data[_key])

tensorflow.keras.layers.ActivityRegularization(**data)