import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/83a2dadae4912c4421b1cc61146d8bddf14f781a.p', 'rb'))
# 'rate' was removed: it was passed as an array, which violates Dropout's scalar rate contract; downstream users must supply a scalar dropout rate.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)