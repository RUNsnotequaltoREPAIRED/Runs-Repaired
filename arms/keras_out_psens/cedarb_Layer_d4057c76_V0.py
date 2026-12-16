import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/d4057c761ce8878d7ac97a50f62e5b4c474884d1.p', 'rb'))
valid_params = set(inspect.signature(tensorflow.keras.layers.Layer.__init__).parameters)
data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.Layer(**data)