import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))
# Removed invalid 'l1' (negative value rejected by Keras); downstream users: no L1 activity penalty is applied to the layer output.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)