import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/0af039f0ec1e76e8442b90e51f6096ccf24923e2.p', 'rb'))
# time_major=True was removed: GRU no longer supports it, so inputs are expected in batch-major layout (batch, timesteps, features).
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)