import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = data['rate'][0]
if 'noise_shape' in data and isinstance(data['noise_shape'], (list, tuple)):
    data['noise_shape'] = tuple(data['noise_shape'])
if 'seed' in data and isinstance(data['seed'], (list, tuple, np.ndarray)):
    data['seed'] = data['seed'][0]

tensorflow.keras.layers.Dropout(**data)