import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/5c6eb04116f216c8b2ce8500fd9555a108bc6920.p', 'rb'))
data.pop('time_major', None)
# Removed time_major=True: inputs must now be batch-major (batch, time, features) downstream.
tensorflow.keras.layers.GRU(**data)