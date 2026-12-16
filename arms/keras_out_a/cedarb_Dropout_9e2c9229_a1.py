import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])

rate = data.get('rate', 0.5)
if isinstance(rate, np.ndarray):
    rate = float(np.asarray(rate).ravel()[0])
data['rate'] = float(min(max(rate, 0.0), 1.0))

tensorflow.keras.layers.Dropout(**data)