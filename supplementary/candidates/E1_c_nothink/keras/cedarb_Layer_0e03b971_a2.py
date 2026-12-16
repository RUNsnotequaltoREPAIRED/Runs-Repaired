import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/0e03b97106f74d71df7e8b4ae8e0452e417f220b.p', 'rb'))
# Note: unexpected string keyword argument removed; downstream layout semantics unchanged.
del data['batch_size']
tensorflow.keras.layers.Layer(**data)