import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/e2597be181bafa4a4c5b3c8e0c3c394f1c63ea9f.p', 'rb'))
# Note: 'time_major=True' was removed; inputs are now assumed batch-major (batch, timesteps, features)
if 'time_major' in data:
    del data['time_major']
tensorflow.keras.layers.LSTM(**data)