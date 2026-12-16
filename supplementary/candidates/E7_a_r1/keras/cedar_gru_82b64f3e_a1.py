import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/82b64f3ee256ab232af25d9486fa1c4d1f30704d.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)