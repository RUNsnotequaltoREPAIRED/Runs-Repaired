import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_arr = np.asarray(data['rate'], dtype=float).ravel()
    if rate_arr.size:
        rate_val = float(rate_arr[0])
        rate_val = min(max(rate_val, 0.0), 1.0)
    else:
        rate_val = 0.5
    data['rate'] = rate_val

tensorflow.keras.layers.SpatialDropout1D(**data)