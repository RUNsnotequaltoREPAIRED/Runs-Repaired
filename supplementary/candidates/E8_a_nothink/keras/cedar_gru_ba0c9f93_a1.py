import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/ba0c9f934c9f0223a40a374569da743482acadda.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)