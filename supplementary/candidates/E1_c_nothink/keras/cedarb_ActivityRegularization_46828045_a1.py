import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
# Removed invalid 'l2' argument: negative value is rejected by the regularizer; downstream users must supply a non-negative float if L2 activity regularization is needed.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)