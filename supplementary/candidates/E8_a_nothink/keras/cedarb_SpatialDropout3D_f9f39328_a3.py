import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (int, float)):
    data['rate'] = float(data['rate'])
    if data['rate'] < 0.0:
        data['rate'] = 0.0
    elif data['rate'] > 1.0:
        data['rate'] = 1.0
tensorflow.keras.layers.SpatialDropout3D(**data)