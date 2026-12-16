import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/163229e2c3e3c652f59a06edbc6821e3e940f581.p', 'rb'))

# Remove keyword arguments not supported by the Attention layer constructor
data.pop('causal', None)

valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters.keys()) - {'self', 'kwargs'}
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**data)