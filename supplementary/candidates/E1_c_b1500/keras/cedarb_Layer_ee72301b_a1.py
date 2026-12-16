import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee72301b699f81318cd75ddbdac5fa9c1d533d81.p', 'rb'))
# Note: 'dynamic=True' removed; in legacy Keras it forced eager (dynamic graph) execution, so downstream users should expect the layer to now run in the default execution mode.
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)