import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))
if 'rate' in data:
    try:
        _rate = float(data['rate'])
    except (TypeError, ValueError):
        _rate = 0.5
    if not (0.0 <= _rate < 1.0):
        _rate = min(max(_rate, 0.0), 0.5)
    data['rate'] = _rate
tensorflow.keras.layers.SpatialDropout3D(**data)