import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))
# 'rate' removed: it was an array (invalid scalar dropout probability); default rate=0.5 now applies, changing dropout strength at runtime
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)