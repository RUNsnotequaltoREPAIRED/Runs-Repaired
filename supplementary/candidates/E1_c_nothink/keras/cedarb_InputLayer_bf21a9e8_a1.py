import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
# Note: `batch_size` was removed; without a `shape` argument InputLayer cannot determine the input layout, so downstream consumers must not assume a fixed batch dimension.
data.pop('batch_size', None)
tensorflow.keras.layers.InputLayer(**data)