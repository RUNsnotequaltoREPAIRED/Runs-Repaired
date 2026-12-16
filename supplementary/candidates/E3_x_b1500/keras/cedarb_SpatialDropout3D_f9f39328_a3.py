import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        rate = np.asarray(rate).ravel()
        if rate.size > 0:
            data['rate'] = float(rate.flat[0])
        else:
            data['rate'] = 0.0
    else:
        try:
            data['rate'] = float(rate)
        except (TypeError, ValueError):
            data['rate'] = 0.0

tensorflow.keras.layers.SpatialDropout3D(**data)