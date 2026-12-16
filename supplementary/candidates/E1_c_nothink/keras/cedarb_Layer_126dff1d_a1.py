import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/126dff1d337433cb5bc729c3c7786fa3ebba5643.p', 'rb'))
# NOTE: 'time_major' removed; inputs must now be provided in (batch, time, features) layout downstream.
tensorflow.keras.layers.Layer(**data)