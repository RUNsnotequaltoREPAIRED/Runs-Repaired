import pickle
import inspect
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/283d67b1b6d6d369313094d8831f8397799006bb.p', 'rb'))

valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters.keys())
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**filtered_data)