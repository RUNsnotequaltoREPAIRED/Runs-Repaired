import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))

# Sanitize the `strides` argument: MaxPool1D requires strides >= 1
# (int or tuple of 1 int). Invalid values are replaced with a safe default.
if 'strides' in data and data['strides'] is not None:
    s = data['strides']
    if isinstance(s, (list, tuple)):
        data['strides'] = tuple(
            int(v) if isinstance(v, (int, np.integer)) and int(v) >= 1 else 1
            for v in s
        )
    elif isinstance(s, (int, np.integer)) and int(s) >= 1:
        data['strides'] = int(s)
    else:
        data['strides'] = 1

tensorflow.keras.layers.MaxPool1D(**data)