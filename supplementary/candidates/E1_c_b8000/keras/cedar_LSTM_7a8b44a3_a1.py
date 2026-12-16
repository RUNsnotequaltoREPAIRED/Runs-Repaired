import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/7a8b44a3be7b6c7223675f05918646fb79e1a255.p', 'rb'))
# 'time_major' removed: input data must now be laid out batch-major as (batch, timesteps, features) rather than time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)