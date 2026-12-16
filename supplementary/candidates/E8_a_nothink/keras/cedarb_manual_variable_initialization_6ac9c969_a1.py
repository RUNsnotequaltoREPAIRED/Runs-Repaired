import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6ac9c969d2a1c660c242da6c3fda7eb0692d55cb.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
elif hasattr(data, 'keys') and 'value' in data:
    tensorflow.keras.backend.manual_variable_initialization = data['value']
else:
    value = data if not hasattr(data, 'keys') else list(data.values())[0]
    tensorflow.keras.backend.manual_variable_initialization = value