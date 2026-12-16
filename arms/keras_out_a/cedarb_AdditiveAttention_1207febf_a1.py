import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))

valid_params = set(inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters) - {'self'}
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**data)