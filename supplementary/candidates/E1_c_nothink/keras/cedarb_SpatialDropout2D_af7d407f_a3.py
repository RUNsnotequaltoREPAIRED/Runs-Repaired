import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/af7d407fc793c6a4c8f99a7e4b9694c60346975d.p', 'rb'))
# The array-valued 'rate' argument was removed; the layer now uses its default dropout rate, affecting dropout strength at runtime.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)