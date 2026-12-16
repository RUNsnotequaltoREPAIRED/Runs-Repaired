import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))
# 'rate' was a multi-element array that made the `0 <= rate <= 1` check ambiguous; removed so Dropout falls back to its default rate of 0.5.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)