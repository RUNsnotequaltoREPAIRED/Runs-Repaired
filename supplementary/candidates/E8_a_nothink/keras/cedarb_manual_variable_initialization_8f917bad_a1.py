import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/8f917baddfe936f24cfcd5f5f2abf1d94000d3b5.p', 'rb'))

if hasattr(tensorflow.keras.backend, "manual_variable_initialization"):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    if "value" in data:
        tensorflow.config.experimental.enable_op_determinism() if data["value"] else None