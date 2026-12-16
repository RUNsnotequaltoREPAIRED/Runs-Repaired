import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/152e917867c211aae3b59ae07791c9f7ffe99a98.p', 'rb'))

if 'rate' in data:
    rate_arr = np.asarray(data['rate']).ravel()
    rate_val = float(rate_arr[0]) if rate_arr.size > 0 else 0.0
    data['rate'] = min(max(rate_val, 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)