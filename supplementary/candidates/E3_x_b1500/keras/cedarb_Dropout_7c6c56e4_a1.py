import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))

# 'rate' must be a scalar float in [0, 1]; the pickled value is a numpy array.
if 'rate' in data:
    rate_arr = np.asarray(data['rate']).ravel()
    if rate_arr.size > 0:
        rate_val = float(rate_arr[0])
    else:
        rate_val = 0.5
    rate_val = min(max(rate_val, 0.0), 1.0)
    data['rate'] = rate_val

tensorflow.keras.layers.Dropout(**data)