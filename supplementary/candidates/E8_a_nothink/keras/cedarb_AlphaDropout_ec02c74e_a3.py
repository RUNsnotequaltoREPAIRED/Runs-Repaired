import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ec02c74e85308ab49fe0c9fd8fc311bbd480ee6e.p', 'rb'))
import inspect
valid_params = inspect.signature(tensorflow.keras.layers.AlphaDropout.__init__).parameters
filtered = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.AlphaDropout(**filtered)