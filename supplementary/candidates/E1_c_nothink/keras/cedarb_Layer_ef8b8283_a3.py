import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ef8b8283223e514500993b4d2331aea0a944c53a.p', 'rb'))
# 'dtype' removed: downstream dtype inference now falls back to default instead of the specified string value
data.pop('dtype', None)
tensorflow.keras.layers.Layer(**data)