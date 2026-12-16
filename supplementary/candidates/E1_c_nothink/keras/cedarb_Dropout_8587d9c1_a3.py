import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))
data.pop('rate', None)
# 'rate' was an array; removed so Dropout uses its default rate=0.5 (no layout semantics affected)
tensorflow.keras.layers.Dropout(**data)