import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/d961111356f1a08288456e071c8807aefec4485a.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)