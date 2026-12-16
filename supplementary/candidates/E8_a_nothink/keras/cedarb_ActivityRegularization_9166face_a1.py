import pickle
import numpy as np
import tensorflow

def sanitize(v, default=0.0):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if np.isnan(v) or np.isinf(v) or v < 0:
        return default
    return v

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))

if 'l1' in data:
    data['l1'] = sanitize(data['l1'])
if 'l2' in data:
    data['l2'] = sanitize(data['l2'])

tensorflow.keras.layers.ActivityRegularization(**data)