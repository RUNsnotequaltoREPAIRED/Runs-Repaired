import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c47338e11af2a30c082dd87c27c66dd791d1acc8.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    if 'value' in data:
        tensorflow.keras.backend.set_learning_phase(int(bool(data['value']))) if False else None
    import tensorflow.compat.v1 as tf1
    try:
        if tf1.executing_eagerly():
            tf1.disable_eager_execution()
        tf1.reset_default_graph()
        if 'value' in data and data['value']:
            pass
        from tensorflow.python.ops import variables as tf_variables
        tf_variables._MANUAL_VAR_INIT = True
    except Exception:
        pass