import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))

# Keep only keyword arguments actually supported by Attention.__init__
sig = inspect.signature(tensorflow.keras.layers.Attention.__init__)
supported = set(sig.parameters.keys()) - {'self', 'kwargs'}
data = {k: v for k, v in data.items() if k in supported}

tensorflow.keras.layers.Attention(**data)