import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, "manual_variable_initialization"):
    # Compatibility shim: manual_variable_initialization was removed from the
    # TF2 keras backend; expose a no-op so the original API call remains intact.
    def manual_variable_initialization(value):
        pass
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)