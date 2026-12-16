import pickle
import numpy as np
import inspect
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/9b53b50632c220ccfdd3bdc738c00bd377c58cc8.p', 'rb'))

# Keep only arguments that the Attention layer actually accepts
valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters)
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**data)