import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))

if 'rate' in data and data['rate'] is not None and np.ndim(data['rate']) > 0:
    rate = np.asarray(data['rate'], dtype=float).ravel()
    data['rate'] = float(np.clip(rate.mean(), 0.0, 1.0))

tensorflow.keras.layers.Dropout(**data)