import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = float(data['rate'])
    if not (0.0 <= rate < 1.0):
        rate = min(max(rate, 0.0), 0.99)
    data['rate'] = rate
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout3D(**data)