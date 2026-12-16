import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))

rate = data.get('rate', 0.0)
if not np.isscalar(rate):
    arr = np.asarray(rate, dtype=float).ravel()
    rate = float(arr[0]) if arr.size > 0 else 0.0
rate = float(rate)
if rate < 0.0:
    rate = 0.0
elif rate > 1.0:
    rate = 1.0
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)