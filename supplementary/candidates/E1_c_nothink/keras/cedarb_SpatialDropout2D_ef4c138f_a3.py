import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9d9b2cfea3c8.p', 'rb'))
# 'rate' removed: it was passed as an array-like, invalid for a scalar dropout probability; default rate (0.5) is now used
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)