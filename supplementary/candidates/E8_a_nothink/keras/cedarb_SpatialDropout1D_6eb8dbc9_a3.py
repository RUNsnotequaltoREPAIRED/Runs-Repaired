import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/6eb8dbc9531c138d6ca2d0a06249217e3a2e3c51.p', 'rb'))
if 'rate' in data:
    r = data['rate']
    r = float(np.ravel(r)[0]) if np.ndim(r) > 0 else float(r)
    data['rate'] = abs(r) % 1.0
tensorflow.keras.layers.SpatialDropout1D(**data)