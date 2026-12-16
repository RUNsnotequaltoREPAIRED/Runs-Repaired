import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f9e6fefc556b64f5d1fc2bafebd6d44be776ff9f.p', 'rb'))

params = inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters
accepted = {name for name, p in params.items()
            if name != 'self' and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
if any(p.kind == p.VAR_KEYWORD for p in params.values()):
    accepted |= {'name', 'trainable', 'dtype', 'input_shape',
                 'batch_input_shape', 'batch_size', 'weights',
                 'activity_regularizer', 'autocast'}

filtered = {k: v for k, v in data.items() if k in accepted}

tensorflow.keras.layers.Attention(**filtered)