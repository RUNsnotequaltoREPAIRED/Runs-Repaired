import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/8cf8ec36add1a5d7eb5f60a671f9330cc41859c1.p', 'rb'))

# Normalize argument types so the layer constructor accepts them
if 'rate' in data:
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
if 'seed' in data:
    data['seed'] = int(np.asarray(data['seed']).ravel()[0])
if 'noise_shape' in data and data['noise_shape'] is not None:
    data['noise_shape'] = [int(x) for x in np.asarray(data['noise_shape']).ravel()]

tensorflow.keras.layers.AlphaDropout(**data)