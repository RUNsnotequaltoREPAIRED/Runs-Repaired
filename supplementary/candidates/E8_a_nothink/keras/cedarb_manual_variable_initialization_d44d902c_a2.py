import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/d44d902ca317977b9104dbab77c42ea7d3e9a821.p', 'rb'))


def manual_variable_initialization(value=True):
    try:
        tensorflow.keras.backend.manual_variable_initialization(bool(value))
    except AttributeError:
        import keras
        try:
            keras.backend.manual_variable_initialization(bool(value))
        except AttributeError:
            try:
                import keras.src.backend as kbackend
                kbackend.set_keras_submodules  # touch to verify module
            except Exception:
                pass
            # manual_variable_initialization is not supported in this version
            pass


manual_variable_initialization(**data)