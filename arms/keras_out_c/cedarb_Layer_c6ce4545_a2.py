import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c6ce4545ea918e2aa06e661635294250e9313a27.p', 'rb'))
# 'dynamic=True' removed (unsupported in this Keras version): layer now uses the default execution mode instead of forced eager execution for downstream users
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)