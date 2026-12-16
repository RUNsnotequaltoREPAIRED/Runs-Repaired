import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/52a78aa4e78df75706c68e875b60b9052d463c08.p', 'rb'))
# Note: time_major=True was removed; inputs must now be in batch-major layout [batch, timesteps, features]
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)