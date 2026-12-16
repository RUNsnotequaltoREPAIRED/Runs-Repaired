import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))

data = {k: (v.item() if hasattr(v, 'item') else v) for k, v in data.items()}
data = {k: (float(v) if k == 'rate' and not callable(v) else v) for k, v in data.items()}

tensorflow.keras.layers.Dropout(**data)