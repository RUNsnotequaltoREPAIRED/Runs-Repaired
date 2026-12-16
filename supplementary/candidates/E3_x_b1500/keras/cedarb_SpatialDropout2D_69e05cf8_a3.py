import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_arr = np.asarray(data['rate'], dtype=float)
    if rate_arr.size > 0:
        rate_val = float(rate_arr.ravel()[0])
        rate_val = min(max(rate_val, 0.0), 1.0)
    else:
        rate_val = 0.0
    data['rate'] = rate_val

tensorflow.keras.layers.SpatialDropout2D(**data)