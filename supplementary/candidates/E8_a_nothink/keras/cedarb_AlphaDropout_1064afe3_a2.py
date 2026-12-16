import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/1064afe3d2d2a061bcbd41ce5dd4ca7f72a8d82a.p', 'rb'))
supported = {'rate', 'seed', 'name', 'trainable', 'dtype', 'dynamic'}
data = {k: v for k, v in data.items() if k in supported and k in tensorflow.keras.layers.AlphaDropout.__init__.__code__.co_varnames}
tensorflow.keras.layers.AlphaDropout(**data)