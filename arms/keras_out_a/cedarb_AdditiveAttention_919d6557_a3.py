import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/919d65570dcacd495b5c3b9f8f63712a234ea06c.p', 'rb'))
valid_params = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters
data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.AdditiveAttention(**data)