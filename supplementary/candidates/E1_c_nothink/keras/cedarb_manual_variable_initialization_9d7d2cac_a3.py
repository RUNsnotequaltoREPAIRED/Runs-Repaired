import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))
# manual_variable_initialization is removed in this Keras backend version; no arguments apply
tf.keras.backend.manual_variable_initialization(**data)