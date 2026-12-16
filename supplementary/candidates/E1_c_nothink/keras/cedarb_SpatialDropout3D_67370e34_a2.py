import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/67370e34960e8fa767cac24ea85da8080de9df15.p', 'rb'))
data.pop('rate', None)
# NOTE: original 'rate' argument removed (empty list, invalid float); default rate 0.0 used, dropout disabled
tensorflow.keras.layers.SpatialDropout3D(**data)