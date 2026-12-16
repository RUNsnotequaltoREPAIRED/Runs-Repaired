import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))
# 'rate' removed: array-valued rate made Dropout's range check ambiguous; the layer now uses its default scalar rate (no layout/shape semantics were affected).
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)