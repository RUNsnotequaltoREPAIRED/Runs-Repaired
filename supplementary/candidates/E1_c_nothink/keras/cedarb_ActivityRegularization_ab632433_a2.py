import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))
# Removed invalid 'l2' argument (negative value rejected by Keras); downstream users must re-specify l2 if regularization is needed.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)