import pickle
import numpy as np
import tensorflow
import inspect
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters) - {'self', 'kwargs'}
data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.Attention(**data)