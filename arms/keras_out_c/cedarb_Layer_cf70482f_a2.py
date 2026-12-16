import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/cf70482fd40bead1040ae26c1a3b4cf1050f6b89.p', 'rb'))
# Removed invalid `name` argument (contained forbidden character `/`); the layer now uses Keras' auto-generated name and no runtime layout semantics are affected.
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)