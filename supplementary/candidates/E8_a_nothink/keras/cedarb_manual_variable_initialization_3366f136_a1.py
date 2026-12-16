import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))

def manual_variable_initialization(value):
    import tensorflow.python.eager.context as context
    tf_config = tensorflow.compat.v1.ConfigProto(
        intra_op_parallelism_threads=1,
        inter_op_parallelism_threads=1
    )
    sess = tensorflow.compat.v1.Session(config=tf_config).graph
    if not hasattr(tensorflow.keras.backend, '_manual_variable_init'):
        tensorflow.keras.backend._manual_variable_init = False
    tensorflow.keras.backend._manual_variable_init = bool(value)

if 'value' in data or (isinstance(data, dict) and data):
    manual_variable_initialization(**data)
else:
    pass