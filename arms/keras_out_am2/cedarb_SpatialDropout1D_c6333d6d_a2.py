import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or data['rate'] < 0 or data['rate'] >= 1):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)