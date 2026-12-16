import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = rate.flatten()
        rate = float(rate[0]) if rate.size > 0 else 0.5
    else:
        rate = float(rate)
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)