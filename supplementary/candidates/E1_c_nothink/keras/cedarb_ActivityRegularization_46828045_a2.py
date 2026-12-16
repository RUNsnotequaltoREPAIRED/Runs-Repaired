import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
# Removed invalid l2 argument (negative value); downstream users must supply a non-negative l2 float if L2 activity regularization is desired.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)