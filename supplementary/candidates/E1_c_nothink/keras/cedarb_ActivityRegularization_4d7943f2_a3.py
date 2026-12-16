import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))
# Removed l1: invalid negative value would raise ValueError; no L1 activity penalty is applied.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)