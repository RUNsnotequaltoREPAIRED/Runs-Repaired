import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/49f36d1fe87e3adba5984b124423517fe3574fe4.p', 'rb'))
# name removed: invalid name string (contains '/' and non-string-safe characters); layer will use an auto-generated name
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)