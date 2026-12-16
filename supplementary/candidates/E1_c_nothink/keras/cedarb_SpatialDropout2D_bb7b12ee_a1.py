import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))
# rate was supplied as an array; scalar rate expected, array semantics removed
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)