import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

backend = tensorflow.keras.backend
fn = getattr(backend, 'manual_variable_initialization', None)

if fn is None:
    try:
        fn = tensorflow.compat.v1.keras.backend.manual_variable_initialization
    except AttributeError:
        fn = None

if fn is None:
    try:
        import tf_keras
        fn = tf_keras.backend.manual_variable_initialization
    except Exception:
        fn = None

if fn is not None:
    fn(**data)