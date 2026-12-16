import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))
# Removed invalid l2 (negative value); downstream users relying on its regularization strength must supply a valid non-negative l2 themselves.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)