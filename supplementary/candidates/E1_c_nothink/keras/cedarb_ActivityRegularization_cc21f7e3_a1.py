import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))
# Removed invalid argument 'l1': negative L1 regularization value is rejected by Keras; downstream L1 penalty semantics are now absent (l1 defaults to 0.0)
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)