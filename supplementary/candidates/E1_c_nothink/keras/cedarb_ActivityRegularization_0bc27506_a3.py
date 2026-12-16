import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))
# l1 removed: negative value is invalid for ActivityRegularization; downstream users should supply a non-negative l1 regularization factor.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)