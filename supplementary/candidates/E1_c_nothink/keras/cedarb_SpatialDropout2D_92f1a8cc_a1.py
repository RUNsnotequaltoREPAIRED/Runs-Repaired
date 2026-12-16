import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))
# 'rate' was an array value; removed so the layer uses its default rate, changing the effective dropout probability for downstream users.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)