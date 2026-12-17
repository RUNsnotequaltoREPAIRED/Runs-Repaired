import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/52a78aa4e78df75706c68e875b60b9052d463c08.p', 'rb'))
data.pop('time_major', None)
# Note: time_major is unsupported; inputs must now be batch-major (batch, timesteps, features).
tensorflow.keras.layers.LSTM(**data)