import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/b2658166b2362aee8f67b3028e9335db730c4501.p', 'rb'))
# Removed 'dynamic=False': the layer now runs in the framework's default execution mode (graph/static) rather than an explicitly declared one; downstream users relying on forced static-graph behavior inherit the default
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)