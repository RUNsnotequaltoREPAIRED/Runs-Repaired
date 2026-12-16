import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/ba0c9f934c9f0223a40a374569da743482acadda.p', 'rb'))
data = {k: v for k, v in data.items() if k != 'time_major'}
tensorflow.keras.layers.GRU(**data)