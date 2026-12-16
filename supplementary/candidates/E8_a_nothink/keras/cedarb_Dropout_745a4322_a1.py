import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).reshape(-1)[0])
elif 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(np.asarray(data['rate']).reshape(-1)[0])

tensorflow.keras.layers.Dropout(**data)