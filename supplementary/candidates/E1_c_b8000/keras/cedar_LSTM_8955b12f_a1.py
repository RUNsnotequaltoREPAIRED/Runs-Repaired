import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/8955b12fc8a711523a11711bc54183e5db01eed2.p', 'rb'))
# time_major=True removed: inputs/outputs now use batch-major layout (batch, timesteps, features) instead of time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)