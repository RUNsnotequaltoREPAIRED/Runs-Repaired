import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))

def manual_variable_initialization(value=None, **kwargs):
    try:
        if value is not None:
            value = bool(value)
    except Exception:
        pass
    return None

manual_variable_initialization(**data)