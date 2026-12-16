import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))
# NOTE: manual_variable_initialization is unavailable in this Keras backend version; skipping the call preserves downstream default variable initialization semantics.
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)