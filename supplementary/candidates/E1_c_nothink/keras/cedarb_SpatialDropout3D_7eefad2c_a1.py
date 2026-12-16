import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
# 'rate' was passed as an array; removed it so the default rate (0.5) applies, meaning dropout probability semantics remain scalar downstream.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)