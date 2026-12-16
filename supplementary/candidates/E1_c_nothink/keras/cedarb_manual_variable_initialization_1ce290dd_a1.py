import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))
# Note: manual_variable_initialization is not available in this Keras backend version; no runtime layout arguments apply.
tensorflow.keras.backend.manual_variable_initialization()