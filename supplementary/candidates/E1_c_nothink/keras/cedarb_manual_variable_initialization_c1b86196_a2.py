import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))
# 'value' argument removed: newer Keras backend no longer supports manual_variable_initialization; variables are initialized eagerly, so manual init control no longer applies downstream.
tensorflow.keras.backend.manual_variable_initialization(**{})