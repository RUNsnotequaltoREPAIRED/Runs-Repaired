import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p', 'rb'))

# Sanitize 'rate': convert array-like values to a valid scalar in [0, 1]
if 'rate' in data:
    rate_arr = np.asarray(data['rate']).ravel()
    rate_val = float(rate_arr[0]) if rate_arr.size > 0 else 0.0
    data['rate'] = min(max(rate_val, 0.0), 1.0)

# Sanitize 'seed' if present: convert array-like values to a scalar int
if 'seed' in data and data['seed'] is not None:
    seed_arr = np.asarray(data['seed']).ravel()
    if seed_arr.size > 0:
        data['seed'] = int(seed_arr[0])

tensorflow.keras.layers.Dropout(**data)