import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.PreprocessingLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
# NOTE: experimental.preprocessing.PreprocessingLayer is unavailable in this Keras version; it is deprecated/removed, so no preprocessing arguments apply here.
tf.keras.layers.experimental.preprocessing.PreprocessingLayer(**data)