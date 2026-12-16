import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))
# NOTE: 'l2' was removed; downstream users must be aware that activity L2 regularization is no longer applied.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)