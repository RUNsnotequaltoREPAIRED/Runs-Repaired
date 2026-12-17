import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/e2597be181bafa4a4c5b3c8e0c3c394f1c63ea9f.p', 'rb'))
data.pop('time_major', None)
# time_major removed: LSTM inputs/outputs use batch-major layout (batch, timesteps, features).
tf.keras.layers.LSTM(**data)