import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))
# Note: invalid cropping argument removed; default cropping (1, 1) applies to both start and end of the sequence dimension.
data.pop('cropping', None)
tensorflow.keras.layers.Cropping1D(**data)