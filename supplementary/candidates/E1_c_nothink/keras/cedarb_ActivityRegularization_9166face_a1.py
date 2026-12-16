import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))
# Removing 'l2' changes regularization strength to zero (no L2 activity penalty) for downstream users.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)