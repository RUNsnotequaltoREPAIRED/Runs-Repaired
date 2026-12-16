import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
# l1 removed: negative value is invalid; downstream users must supply a non-negative l1 to restore regularization strength
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)