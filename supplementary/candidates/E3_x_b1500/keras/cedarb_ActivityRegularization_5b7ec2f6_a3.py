import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))


def sanitize_regularizer_value(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return max(value, 0.0)


for key in ('l1', 'l2'):
    if key in data:
        data[key] = sanitize_regularizer_value(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)