import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))

params = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters
valid_kwargs = {k: v for k, v in data.items() if k in params}

tensorflow.keras.layers.AdditiveAttention(**valid_kwargs)