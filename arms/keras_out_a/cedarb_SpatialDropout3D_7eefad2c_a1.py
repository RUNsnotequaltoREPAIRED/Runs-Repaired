import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
if 'rate' in data:
    rate_val = np.asarray(data['rate']).ravel()
    data['rate'] = float(rate_val[0])
tensorflow.keras.layers.SpatialDropout3D(**data)