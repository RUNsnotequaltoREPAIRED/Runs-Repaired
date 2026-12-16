import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))
# 'rate' removed: it was a non-scalar array, which Dropout's `0 <= rate <= 1` check cannot evaluate; the layer's default rate will be used.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)