import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, (np.ndarray, list, tuple)):
    arr = np.ravel(np.asarray(rate))
    rate = float(arr.reshape(-1)[0]) if arr.size else 0.5

rate = float(np.clip(float(rate), 0.0, 1.0))
data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)