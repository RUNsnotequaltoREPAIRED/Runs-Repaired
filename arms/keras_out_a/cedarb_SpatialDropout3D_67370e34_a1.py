import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/67370e34960e8fa767cac24ea85da8080de9df15.p', 'rb'))

rate = data.get('rate')
if not isinstance(rate, (int, float, np.integer, np.floating)) or not (0.0 <= float(rate) <= 1.0):
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout3D(**data)