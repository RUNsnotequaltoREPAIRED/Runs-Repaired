import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))
# NOTE: 'rate' was passed as an array; removed it so the layer uses the default scalar dropout rate (no per-element dropout semantics are supported by this layer).
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)