import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))
# The 'rate' argument was removed: it was a multi-element array, which Dropout's scalar rate validation rejects; the layer now uses the default rate (layout/behavior downstream changes accordingly).
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)