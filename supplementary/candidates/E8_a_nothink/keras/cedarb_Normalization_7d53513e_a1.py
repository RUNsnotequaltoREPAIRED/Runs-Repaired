import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.Normalization/7d53513e503bda3a9783eb10b410af66fd51a584.p', 'rb'))
from tensorflow.keras.layers import Normalization
Normalization(**data)