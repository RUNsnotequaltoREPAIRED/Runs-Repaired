import pickle
import numpy as np
import tensorflow
# The 'rate' argument was removed because it was an array-like value, which cannot be used as a scalar dropout rate; downstream users must supply a scalar rate (default 0.5).
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ab31a1e2edd01bfe3fc5783931d3e653fcf8a166.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)