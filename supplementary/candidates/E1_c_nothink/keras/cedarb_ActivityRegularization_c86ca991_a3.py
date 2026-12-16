import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))
# Removing 'l1' (negative value rejected by Keras); downstream users should note no L1 activity penalty is applied.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)