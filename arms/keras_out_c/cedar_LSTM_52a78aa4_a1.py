import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/52a78aa4e78df75706c68e875b60b9052d463c08.p', 'rb'))
# 'time_major=True' removed: inputs are now interpreted as batch-major [batch, time, feature] instead of time-major [time, batch, feature]
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)