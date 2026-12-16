import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/126dff1d337433cb5bc729c3c7786fa3ebba5643.p', 'rb'))
tensorflow.keras.layers.Layer(**{k: v for k, v in data.items() if k in tensorflow.keras.layers.Layer.__init__.__code__.co_varnames})