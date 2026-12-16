import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))

sig = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__)
valid_keys = set(sig.parameters.keys()) - {'self', 'kwargs'}
data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AdditiveAttention(**data)