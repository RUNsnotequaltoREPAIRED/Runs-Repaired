import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5ad511257.p', 'rb'))
valid_params = set(inspect.signature(tensorflow.keras.layers.Layer.__init__).parameters.keys())
data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.Layer(**data)