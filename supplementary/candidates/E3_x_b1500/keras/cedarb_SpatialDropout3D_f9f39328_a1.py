import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'], dtype=float).ravel()
    data['rate'] = float(rate[0]) if rate.size else 0.5

tensorflow.keras.layers.SpatialDropout3D(**data)