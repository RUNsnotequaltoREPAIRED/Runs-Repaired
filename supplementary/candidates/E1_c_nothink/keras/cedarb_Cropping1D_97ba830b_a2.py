import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))
# Removed invalid 'cropping' argument: negative cropping value has no valid layout semantics; default cropping (1, 1) is now used.
tensorflow.keras.layers.Cropping1D(**data)