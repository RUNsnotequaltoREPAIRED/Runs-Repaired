import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/5cbbd7f1c2e5d86a6facbc3b45cee75210507393.p', 'rb'))
if 'rate' in data and not (isinstance(data['rate'], (int, float)) and 0 <= data['rate'] < 1):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)