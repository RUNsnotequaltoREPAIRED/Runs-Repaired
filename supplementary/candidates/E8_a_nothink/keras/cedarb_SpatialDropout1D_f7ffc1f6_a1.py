import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/f7ffc1f6a3e817145157e81a45ad3b7fa540f8bd.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (int, float, np.floating)):
    rate = float(data['rate'])
    if not (0.0 <= rate <= 1.0):
        data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)