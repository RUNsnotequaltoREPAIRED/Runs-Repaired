import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/af699835107da0660b0931743b30fee2e2ef91a0.p', 'rb'))
# NOTE: the removed argument changed runtime layout semantics; downstream users relying on the previous configuration must account for the default behavior.
tensorflow.keras.backend.manual_variable_initialization()