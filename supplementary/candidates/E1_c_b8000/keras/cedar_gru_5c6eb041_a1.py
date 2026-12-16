import pickle
import numpy as np
import tensorflow
# time_major=True removed (unsupported in this Keras version): inputs are now batch-major [batch, time, features] instead of time-major [time, batch, features]
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/5c6eb04116f216c8b2ce8500fd9555a108bc6920.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)