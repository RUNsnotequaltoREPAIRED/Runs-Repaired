import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/8955b12fc8a711523a11711bc54183e5db01eed2.p', 'rb'))
# Removed 'time_major': inputs are now treated as batch-major [batch, timesteps, features]; transpose inputs previously supplied as time-major [timesteps, batch, features].
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)