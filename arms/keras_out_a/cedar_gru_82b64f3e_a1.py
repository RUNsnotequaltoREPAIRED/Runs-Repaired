import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/82b64f3ee256ab232af25d9486fa1c4d1f30704d.p', 'rb'))
data.pop('time_major', None)
valid_params = set(inspect.signature(tensorflow.keras.layers.GRU.__init__).parameters.keys())
filtered = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.GRU(**filtered)