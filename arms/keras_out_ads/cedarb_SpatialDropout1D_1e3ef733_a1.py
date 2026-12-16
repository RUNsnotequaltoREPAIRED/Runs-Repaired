import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))

# Fix: ensure 'rate' is a scalar, not an array
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        if rate.size == 1:
            data['rate'] = rate.item()
        else:
            data['rate'] = float(rate.flat[0])
    elif isinstance(rate, (list, tuple)):
        if len(rate) == 1:
            data['rate'] = rate[0]
        else:
            data['rate'] = float(rate[0])

tensorflow.keras.layers.SpatialDropout1D(**data)