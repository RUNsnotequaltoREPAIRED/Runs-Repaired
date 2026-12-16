import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))

def sanitize(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    if np.isnan(v) or np.isinf(v):
        return 0.0
    if v < 0:
        return 0.0
    return v

for key in ('l1', 'l2'):
    if key in data:
        data[key] = sanitize(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)