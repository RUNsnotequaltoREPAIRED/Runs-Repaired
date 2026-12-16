import pickle
import inspect
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/361381e732859216bf5380d280b6e3e404d1157c.p', 'rb'))

if not isinstance(data, dict):
    data = {}

valid_params = set(inspect.signature(tensorflow.keras.layers.Layer.__init__).parameters.keys())
filtered = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Layer(**filtered)