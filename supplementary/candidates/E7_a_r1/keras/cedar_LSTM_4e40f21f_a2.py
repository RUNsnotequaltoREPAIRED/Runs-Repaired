import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/4e40f21f36df77a47aa0580ad0ec7cab16bbae6f.p', 'rb') as f:
    data = pickle.load(f, encoding='latin1')

tensorflow.keras.layers.LSTM(**data)