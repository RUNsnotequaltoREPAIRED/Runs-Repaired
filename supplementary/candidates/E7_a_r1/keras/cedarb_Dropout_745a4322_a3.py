import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb') as f:
    data = pickle.load(f)

layer = tensorflow.keras.layers.Dropout(**data)
print(layer)