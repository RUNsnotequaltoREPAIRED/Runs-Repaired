import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/126dff1d337433cb5bc729c3c7786fa3ebba5643.p', 'rb'))
# 'time_major=True' removed: layer now assumes batch-major layout; downstream users must not rely on time-major tensor ordering
data.pop('time_major', None)
tensorflow.keras.layers.Layer(**data)