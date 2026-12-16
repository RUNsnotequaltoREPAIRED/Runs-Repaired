import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/0fd46c3b1b3b66c9bd94b221918f9ea1626befcd.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)