import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9d9b2cfea3c8.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate_val = np.asarray(data['rate'], dtype=float).ravel()
    data['rate'] = float(rate_val[0])

tensorflow.keras.layers.SpatialDropout2D(**data)