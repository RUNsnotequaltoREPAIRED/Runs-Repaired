import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))
# Removed l2: its value was negative, which is invalid for a non-negative regularization penalty; downstream users must supply l2 >= 0.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)