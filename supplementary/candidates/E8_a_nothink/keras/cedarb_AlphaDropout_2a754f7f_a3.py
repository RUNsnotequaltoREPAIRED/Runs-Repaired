import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2a754f7ffd2be066903b8e9dd7aafb2e707abf0e.p', 'rb'))
if isinstance(data, dict):
    data = {k: (int(v) if k == 'seed' and hasattr(v, 'item') else v) for k, v in data.items()}
tensorflow.keras.layers.AlphaDropout(**data)