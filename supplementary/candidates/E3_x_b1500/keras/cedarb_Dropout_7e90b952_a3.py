import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7e90b952f1488b2abe7abb539d8d4538345d9118.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'], dtype=float)
    if rate.ndim == 0:
        rate = float(rate)
    else:
        rate = float(np.clip(rate.ravel()[0], 0.0, 1.0))
    if not (0.0 <= rate <= 1.0):
        rate = float(np.clip(rate, 0.0, 1.0))
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)