import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/9b4be1ac5e47eaed4d119d13f231a43698604f9e.p', 'rb'))
# Removed time_major=True: layouts are batch-major (batch, timesteps, features) by default.
tensorflow.keras.layers.GRU(**data)