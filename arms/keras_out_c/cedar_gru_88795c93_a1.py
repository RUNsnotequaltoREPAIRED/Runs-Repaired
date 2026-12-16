import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/88795c931609bdec5adb841ced6c291ecf3783a9.p', 'rb'))
# Removed time_major=True: inputs are now batch-major [batch, timesteps, features] instead of time-major [timesteps, batch, features]
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)