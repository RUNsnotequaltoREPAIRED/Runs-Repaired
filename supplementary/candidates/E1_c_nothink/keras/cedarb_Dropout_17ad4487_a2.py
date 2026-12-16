import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))
# rate was removed; the removed value was array-like, so the default rate=0.0 now applies (no layout semantics affected)
tensorflow.keras.layers.Dropout(**data)