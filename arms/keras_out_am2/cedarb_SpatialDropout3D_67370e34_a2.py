import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/67370e34960e8fa767cac24ea85da8080de9df15.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or data['rate'] < 0 or data['rate'] >= 1):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout3D(**data)