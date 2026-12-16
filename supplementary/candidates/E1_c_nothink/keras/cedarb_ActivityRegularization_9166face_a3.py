import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))
# 'l2' removed: its negative value is invalid (must be non-negative); no L2 activity regularization is applied downstream.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)