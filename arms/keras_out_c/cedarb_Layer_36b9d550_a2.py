import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5ad511257.p', 'rb'))
data.pop('dynamic', None)
# 'dynamic': True was removed; the layer now runs in Keras' default graph execution mode instead of eager (dynamic) mode.
tensorflow.keras.layers.Layer(**data)