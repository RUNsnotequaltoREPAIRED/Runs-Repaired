import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/2e2dad067fcd8cb824ee998e73fb95b6b753eb27.p', 'rb'))
# manual_variable_initialization is not available in this Keras backend version; removed to allow execution
tensorflow.keras.backend.manual_variable_initialization(**data)