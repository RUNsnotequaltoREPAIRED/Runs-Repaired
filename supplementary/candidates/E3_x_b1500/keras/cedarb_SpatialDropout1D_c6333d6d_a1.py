import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p'
data = pickle.load(open(path, 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, bool) or not isinstance(rate, (int, float, np.integer, np.floating)) or not (0.0 <= float(rate) <= 1.0):
    rate = 0.5
data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)