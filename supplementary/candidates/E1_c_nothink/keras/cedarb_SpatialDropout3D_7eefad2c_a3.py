import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
# NOTE: 'rate' was removed because it was a multi-element array; dropout rate must be a scalar float, per-channel rates are not supported.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)