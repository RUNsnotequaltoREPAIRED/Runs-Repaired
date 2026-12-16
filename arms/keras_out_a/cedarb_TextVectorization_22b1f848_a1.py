import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.TextVectorization/22b1f8486ece7d1d05f1698afee4976168eae194.p', 'rb'))

try:
    TextVectorization = tensorflow.keras.layers.TextVectorization
except AttributeError:
    TextVectorization = tensorflow.keras.layers.experimental.preprocessing.TextVectorization

TextVectorization(**data)