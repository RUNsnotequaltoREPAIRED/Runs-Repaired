import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/88c9a88f04b491dadb7f3ff56413edf8735fab20.p', 'rb'))
# 'time_major' removed: layer now assumes batch-major inputs [batch, time, features] instead of time-major [time, batch, features]
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)