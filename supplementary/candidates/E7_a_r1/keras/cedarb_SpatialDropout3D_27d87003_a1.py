import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/27d870038fd3c5c3aa23f6cbddd4e221f57d2a82.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_val = np.asarray(data['rate']).ravel()
    data['rate'] = float(rate_val[0])

tensorflow.keras.layers.SpatialDropout3D(**data)