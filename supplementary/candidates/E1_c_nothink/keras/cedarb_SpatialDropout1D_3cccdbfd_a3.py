import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))
# 'seed' removed as invalid: rate was invalid (3.61e+306), so a valid default rate of 0.5 is used; seed does not affect layout
tensorflow.keras.layers.SpatialDropout1D(**data)