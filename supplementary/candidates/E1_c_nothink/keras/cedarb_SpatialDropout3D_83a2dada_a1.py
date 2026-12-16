import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/83a2dadae4912c4421b1cc61146d8bddf14f781a.p', 'rb'))
# 'rate' was removed: it was an array (invalid scalar dropout rate), so the layer now uses the default dropout rate, changing the regularization strength at runtime.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)