import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    if "value" in data:
        import keras.backend as K
        K.manual_variable_initialization(data["value"])
    else:
        print("manual_variable_initialization is not available in this Keras version; skipping call.")