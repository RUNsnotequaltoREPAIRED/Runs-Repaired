import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
elif 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])

tensorflow.keras.layers.Dropout(**data)