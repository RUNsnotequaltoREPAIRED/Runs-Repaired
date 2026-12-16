import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))
# Removed invalid negative 'l1' entry; activity L1 regularization defaults to 0.0 (no L1 penalty) at runtime.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)