import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or not (0.0 <= float(data['rate']) <= 1.0)):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)