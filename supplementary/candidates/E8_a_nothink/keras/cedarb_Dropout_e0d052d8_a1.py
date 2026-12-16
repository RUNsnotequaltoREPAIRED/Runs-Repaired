import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))
data = {k: (np.ravel(v).item() if isinstance(v, np.ndarray) and v.size == 1 else v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)