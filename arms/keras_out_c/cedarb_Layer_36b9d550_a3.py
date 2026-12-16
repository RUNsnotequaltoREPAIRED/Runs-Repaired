import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5ad511257.p', 'rb'))
# 'dynamic=True' removed: the layer now defaults to static-graph execution rather than eager/dynamic mode; downstream users relying on eager behavior must account for this.
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)