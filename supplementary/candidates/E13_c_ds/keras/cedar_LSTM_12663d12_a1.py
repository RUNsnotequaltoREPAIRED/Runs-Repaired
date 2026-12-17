import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/12663d12d55171690800a0b7e399d39efdeb980c.p', 'rb'))
if 'time_major' in data:
    data.pop('time_major')
# Note: removing time_major means LSTM input is interpreted as batch-major (batch, time, features), not time-major (time, batch, features).
tensorflow.keras.layers.LSTM(**data)