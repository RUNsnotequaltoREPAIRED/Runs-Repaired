import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee72301b699f81318cd75ddbdac5fa9c1d533d81.p', 'rb'))
data.pop('dynamic', None)
# 'dynamic' removed: default behavior is static/eager layout; dynamic=True is no longer supported by Layer.
tensorflow.keras.layers.Layer(**data)