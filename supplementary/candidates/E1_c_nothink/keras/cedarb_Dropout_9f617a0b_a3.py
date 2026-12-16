import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9f617a0b47dde941946504093804d19d2d34f802.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)