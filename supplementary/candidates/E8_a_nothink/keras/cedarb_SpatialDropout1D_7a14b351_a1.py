import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = float(np.asarray(data['rate']).reshape(-1)[0])
tensorflow.keras.layers.SpatialDropout1D(**data)