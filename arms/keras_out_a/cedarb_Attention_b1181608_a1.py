import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b1181608454321c6dc93a1fd451cdffa97c51a3b.p', 'rb'))

try:
    valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters)
except (TypeError, ValueError):
    valid_params = {'use_scale', 'score_metric'}

filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**filtered_data)