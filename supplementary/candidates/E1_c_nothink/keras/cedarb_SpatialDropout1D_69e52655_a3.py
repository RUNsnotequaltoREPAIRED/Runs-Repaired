import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))
# 'rate' removed: it was an invalid empty value; layer will use the default dropout rate
tensorflow.keras.layers.SpatialDropout1D(**{k: v for k, v in data.items() if k != 'rate'})