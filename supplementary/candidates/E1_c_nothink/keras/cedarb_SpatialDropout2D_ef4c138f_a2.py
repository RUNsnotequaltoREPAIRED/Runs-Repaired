import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9d9b2cfea3c8.p', 'rb'))
# 'rate' was removed: it was an array (invalid scalar dropout rate); the layer now uses the default rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)