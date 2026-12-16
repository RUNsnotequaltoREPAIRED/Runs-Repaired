import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))
# 'rate' was removed: it was an array-valued argument that caused an ambiguous truth-value error; the layer now uses the default rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)