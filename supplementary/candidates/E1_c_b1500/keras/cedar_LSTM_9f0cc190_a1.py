import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/9f0cc190f882d4ab07fe6e197a4116840b4dac09.p', 'rb'))
# 'time_major' removed: inputs are now expected in the default batch-major layout (batch, timesteps, features) instead of time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)