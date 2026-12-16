import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
data.pop('l1', None)
# Note: the invalid l1 argument was removed; no L1 regularization is applied to the layer activity.
tensorflow.keras.layers.ActivityRegularization(**data)