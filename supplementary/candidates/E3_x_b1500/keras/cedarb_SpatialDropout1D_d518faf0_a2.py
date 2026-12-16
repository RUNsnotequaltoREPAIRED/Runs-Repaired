import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d518faf08d3e66aab4b9db11eeb08c6dec753046.p', 'rb'))

if 'rate' in data:
    rate = np.asarray(data['rate'])
    if rate.ndim > 0:
        rate = rate.ravel()[0]
    data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)