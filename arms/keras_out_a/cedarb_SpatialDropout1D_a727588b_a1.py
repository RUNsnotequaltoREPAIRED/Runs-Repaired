import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))

# 'rate' must be a scalar in [0, 1]; convert array-like values to a valid scalar
if 'rate' in data and not np.isscalar(data['rate']):
    arr = np.asarray(data['rate'], dtype=float).ravel()
    rate_val = float(arr[0]) if arr.size > 0 else 0.0
    data['rate'] = min(max(rate_val, 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout1D(**data)