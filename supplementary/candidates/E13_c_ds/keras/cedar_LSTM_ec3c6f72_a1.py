import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/ec3c6f72721f345f5bac242b280b15a5eb9da80c.p', 'rb'))
data.pop('time_major', None)  # time_major=True removed: Keras LSTM now uses default batch-major layout (batch, timesteps, features); downstream users must transpose inputs previously supplied as (timesteps, batch, features).
tensorflow.keras.layers.LSTM(**data)