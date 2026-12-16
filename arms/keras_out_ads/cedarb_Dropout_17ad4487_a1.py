import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        if rate.size == 0:
            data['rate'] = 0.5
        else:
            data['rate'] = float(rate.ravel()[0])
    elif isinstance(rate, (list, tuple)):
        rate_arr = np.asarray(rate)
        if rate_arr.size == 0:
            data['rate'] = 0.5
        else:
            data['rate'] = float(rate_arr.ravel()[0])
    else:
        data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)