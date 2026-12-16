import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))
# l2 was removed: its negative value is invalid for regularization strength semantics.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)