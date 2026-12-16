import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))
# Removed invalid 'l2' argument: negative value is not allowed for ActivityRegularization; downstream users must supply a non-negative l2 (default 0.0) to retain regularization behavior.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)