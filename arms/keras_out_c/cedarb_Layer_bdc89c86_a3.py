import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/bdc89c86a14bc2bb93343d0f6f76880c6c8c5d44.p', 'rb'))
# 'dynamic=False' removed: the layer falls back to the default static-graph execution mode; downstream users must not rely on any forced eager/dynamic execution behavior.
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)