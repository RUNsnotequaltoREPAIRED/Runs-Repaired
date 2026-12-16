import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/7d6bb3267bdd2e840929d04a63cb8a504e80c439.p', 'rb'))
# Note: 'time_major' removed; inputs are now expected in batch-major layout (batch, time, features) rather than time-major (time, batch, features), so downstream sequences must be transposed accordingly.
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)