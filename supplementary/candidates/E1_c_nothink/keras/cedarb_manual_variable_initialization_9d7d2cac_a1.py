import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))
# manual_variable_initialization was removed; no runtime layout semantics (not time_major)
if 'value' in data:
    # 'value' argument no longer supported in this Keras backend version
    data.pop('value')
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    tensorflow.keras.backend.manual_variable_initialization = data.get('value', False)