import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e4c1da44bf04de46df91fb5dc4c31f79e80d7b8.p', 'rb'))
# 'rate' removed: invalid out-of-range value; layer now uses default dropout rate
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)