import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))

# Filter out keyword arguments not accepted by the current AdditiveAttention signature
valid_params = set(inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters.keys())
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)