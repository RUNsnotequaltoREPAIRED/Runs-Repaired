import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))
# NOTE: 'l2' argument removed because its value was a negative float, which is invalid; downstream users should be aware l2 activity regularization is no longer applied.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)