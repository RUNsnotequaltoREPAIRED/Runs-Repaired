import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/9b4be1ac5e47eaed4d119d13f231a43698604f9e.p', 'rb'))
# Layout note: 'time_major' has been removed; inputs/outputs now default to batch-major shape (batch, timesteps, features), so downstream users must not assume time-major (timesteps, batch, features) layout.
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)