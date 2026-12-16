import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0aeebc6229a3f93438439f8d5219fe2611174d70.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_arr = np.asarray(data['rate'])
    if rate_arr.ndim > 0:
        data['rate'] = float(rate_arr.ravel()[0])
    else:
        data['rate'] = float(rate_arr)

tensorflow.keras.layers.SpatialDropout1D(**data)