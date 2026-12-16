import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))
# l1 removed: negative l1 is invalid; no L1 activity penalty will be applied
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)