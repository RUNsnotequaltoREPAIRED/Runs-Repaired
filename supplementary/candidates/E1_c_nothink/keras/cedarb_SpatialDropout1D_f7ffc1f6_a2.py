import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/f7ffc1f6a3e817145157e81a45ad3b7fa540f8bd.p', 'rb'))
data.pop('rate', None)
# NOTE: removing 'rate' means SpatialDropout1D uses the default rate=0.5 dropout probability
tensorflow.keras.layers.SpatialDropout1D(**data)