import pickle
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/e756c95f979506f67579ae03a214702a7f0ca171.p', 'rb'))

valid_keys = {'name', 'trainable', 'dtype', 'dynamic'}
filtered = {k: v for k, v in data.items() if k in valid_keys} if isinstance(data, dict) else {}

tensorflow.keras.layers.Layer(**filtered)