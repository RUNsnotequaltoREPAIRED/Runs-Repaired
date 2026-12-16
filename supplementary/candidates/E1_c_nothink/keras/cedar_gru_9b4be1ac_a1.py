import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/9b4be1ac5e47eaed4d119d13f231a43698604f9e.p', 'rb'))
# Note: 'time_major' removed; input is now assumed batch-major (batch, timesteps, features)
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)