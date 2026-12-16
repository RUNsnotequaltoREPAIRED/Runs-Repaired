import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_arr = np.asarray(data['rate']).ravel()
    if rate_arr.size > 0:
        rate_val = float(rate_arr[0])
        rate_val = min(max(rate_val, 0.0), 1.0)
    else:
        rate_val = 0.0
    data['rate'] = rate_val

tensorflow.keras.layers.SpatialDropout1D(**data)