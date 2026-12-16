import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))
# 'rate' removed: array-valued rate caused ambiguous truth value; default rate=0.0 is used (no dropout applied at construction)
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)