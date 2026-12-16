import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))
data.pop('negative_slope', None)
# negative_slope removed: default positive slope (0.3) replaces invalid negative value
tensorflow.keras.layers.LeakyReLU(**data)