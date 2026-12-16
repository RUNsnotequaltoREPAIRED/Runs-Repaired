import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))

def sanitize(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(v) or np.isinf(v) or v < 0:
        return default
    return v

for key in ('l1', 'l2'):
    if key in data:
        data[key] = sanitize(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)