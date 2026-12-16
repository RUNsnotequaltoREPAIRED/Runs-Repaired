import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5ad511257.p', 'rb'))
# Removed 'dynamic=True': layer now builds statically (graph mode) instead of dynamic/eager execution; downstream code must not rely on eager-style dynamic build behavior.
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)