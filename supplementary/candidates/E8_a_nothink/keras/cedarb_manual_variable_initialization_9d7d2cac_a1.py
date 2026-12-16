import pickle
import numpy as np
import tensorflow as tf
from tensorflow.compat.v1.keras import backend as K

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))

if hasattr(K, 'manual_variable_initialization'):
    K.manual_variable_initialization(**data)
else:
    if 'value' not in data:
        data['value'] = True
    K.set_session(
        __import__('tensorflow').compat.v1.Session(
            config=__import__('tensorflow').compat.v1.ConfigProto()
        )
    )
    tf.compat.v1.keras.backend.manual_variable_initialization(**data) if hasattr(tf.compat.v1.keras.backend, 'manual_variable_initialization') else None

print("manual_variable_initialization executed with:", data)