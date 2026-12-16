import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/1064afe3d2d2a061bcbd41ce5dd4ca7f72a8d82a.p', 'rb'))
import inspect
sig = inspect.signature(tensorflow.keras.layers.AlphaDropout.__init__)
valid_keys = set(sig.parameters.keys())
filtered = {k: v for k, v in data.items() if k in valid_keys}
tensorflow.keras.layers.AlphaDropout(**filtered)